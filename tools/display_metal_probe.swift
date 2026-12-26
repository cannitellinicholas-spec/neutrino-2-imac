import AppKit
import CoreGraphics
import Foundation
import Metal
import QuartzCore

// Lightweight dual-display CAMetalLayer / CADisplayLink presentedTime hitch tracker
// for Spec 06 Section 4 (zero external dependencies; uses AppKit, Metal, QuartzCore, CoreGraphics).

private let probeShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct ProbeUniforms {
    float bar_x;
    float bar_width;
    float bar_height;
    float hue_phase;
};

struct VertexOut {
    float4 position [[position]];
};

vertex VertexOut probe_vs(uint vid [[vertex_id]],
                          constant ProbeUniforms &u [[buffer(0)]]) {
    constexpr float2 corners[4] = {
        float2(0.0, 0.0),
        float2(1.0, 0.0),
        float2(0.0, 1.0),
        float2(1.0, 1.0)
    };
    float2 p = corners[vid];
    float x = mix(u.bar_x, u.bar_x + u.bar_width, p.x);
    float y = mix(0.5 - u.bar_height * 0.5, 0.5 + u.bar_height * 0.5, p.y);
    VertexOut out;
    out.position = float4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

fragment float4 probe_fs(VertexOut in [[stage_in]],
                         constant ProbeUniforms &u [[buffer(0)]]) {
    float pulse = 0.78 + 0.22 * sin(u.hue_phase);
    return float4(0.18 * pulse, 0.85 * pulse, 0.56 * pulse, 1.0);
}
"""

private struct ProbeUniforms {
    var barX: Float
    var barWidth: Float
    var barHeight: Float
    var huePhase: Float
}

private struct ProbeConfig {
    var allowSingleDisplay: Bool = false
    var durationSec: Double = 0.0
    var windowSizePx: Int = 256
    var wsIntervalMs: Int = 50
}

private func printUsage() {
    let usage = """
    Usage: display_metal_probe [options]
      --allow-single-display   Do not exit 1 when fewer than 2 displays are online
      --duration <sec>         Stop cleanly after <sec> seconds (0 = until SIGTERM/SIGINT)
      --window-size <px>       Probe window pixel width/height (default: 256, range: 32..1024)
      --ws-interval-ms <ms>    WindowServer RTT poll interval in ms (default: 50, range: 10..1000)
      -h, --help               Show this help message
    """
    fputs(usage, stderr)
}

private func parseArgs() -> ProbeConfig {
    var cfg = ProbeConfig()
    let args = Array(CommandLine.arguments.dropFirst())
    var i = 0
    while i < args.count {
        let arg = args[i]
        switch arg {
        case "--allow-single-display":
            cfg.allowSingleDisplay = true
        case "--duration":
            i += 1
            guard i < args.count, let v = Double(args[i]), v.isFinite, v >= 0.0 else {
                fputs("ERROR: --duration requires a non-negative finite number\n", stderr)
                exit(1)
            }
            cfg.durationSec = v
        case "--window-size":
            i += 1
            guard i < args.count, let v = Int(args[i]), v >= 32, v <= 1024 else {
                fputs("ERROR: --window-size requires an integer in [32, 1024]\n", stderr)
                exit(1)
            }
            cfg.windowSizePx = v
        case "--ws-interval-ms":
            i += 1
            guard i < args.count, let v = Int(args[i]), v >= 10, v <= 1000 else {
                fputs("ERROR: --ws-interval-ms requires an integer in [10, 1000]\n", stderr)
                exit(1)
            }
            cfg.wsIntervalMs = v
        case "-h", "--help":
            printUsage()
            exit(0)
        default:
            fputs("ERROR: unknown argument: \(arg)\n", stderr)
            printUsage()
            exit(1)
        }
        i += 1
    }
    return cfg
}

private func roundFinite(_ value: Double, places: Int = 4) -> Double {
    guard value.isFinite else { return 0.0 }
    let scale = pow(10.0, Double(places))
    return (value * scale).rounded() / scale
}

private func wallNow() -> Double {
    return roundFinite(Date().timeIntervalSince1970, places: 6)
}

private final class JsonlWriter: @unchecked Sendable {
    private let lock = NSLock()
    private var brokenPipe = false

    func emit(_ payload: [String: Any]) {
        guard JSONSerialization.isValidJSONObject(payload),
              let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]) else {
            return
        }
        lock.lock()
        defer { lock.unlock() }
        guard !brokenPipe else { return }
        let wrote = data.withUnsafeBytes { rawBuf -> Int in
            guard let base = rawBuf.baseAddress else { return 0 }
            return fwrite(base, 1, rawBuf.count, stdout)
        }
        if wrote != data.count || fputc(0x0A, stdout) == EOF || fflush(stdout) != 0 {
            brokenPipe = true
        }
    }
}

private struct DisplayInfo {
    let displayID: CGDirectDisplayID
    let screen: NSScreen
    let name: String
    let label: String
    let widthPx: Int
    let heightPx: Int
    let scale: CGFloat
    let refreshHz: Double
    let targetMs: Double
    let isBuiltin: Bool
}

private func displayLabel(widthPx: Int, heightPx: Int, isBuiltin: Bool) -> String {
    if widthPx >= 5000 || (isBuiltin && widthPx >= 2560) {
        return "5k"
    }
    if widthPx == 1920 && heightPx == 1080 {
        return "1080p"
    }
    if widthPx >= 3840 && heightPx >= 2160 {
        return "4k"
    }
    if heightPx == 1440 {
        return "1440p"
    }
    return "\(widthPx)x\(heightPx)"
}

private func onlineDisplayCount() -> Int {
    var count: UInt32 = 0
    guard CGGetOnlineDisplayList(0, nil, &count) == .success else { return 0 }
    return Int(count)
}

private func enumerateDisplays() -> [DisplayInfo] {
    var seen = Set<CGDirectDisplayID>()
    var results: [DisplayInfo] = []
    let key = NSDeviceDescriptionKey("NSScreenNumber")

    for screen in NSScreen.screens {
        guard let num = screen.deviceDescription[key] as? NSNumber else { continue }
        let displayID = CGDirectDisplayID(num.uint32Value)
        if seen.contains(displayID) { continue }
        seen.insert(displayID)

        let mode = CGDisplayCopyDisplayMode(displayID)
        let scale = max(1.0, screen.backingScaleFactor)
        let widthPx = mode?.pixelWidth ?? Int((screen.frame.width * scale).rounded())
        let heightPx = mode?.pixelHeight ?? Int((screen.frame.height * scale).rounded())
        let isBuiltin = CGDisplayIsBuiltin(displayID) != 0

        var hz = mode?.refreshRate ?? 0.0
        if hz <= 0.0 || !hz.isFinite {
            let maxFps = screen.maximumFramesPerSecond
            hz = maxFps > 0 ? Double(maxFps) : 60.0
        }
        let targetMs = 1000.0 / hz
        let label = displayLabel(widthPx: widthPx, heightPx: heightPx, isBuiltin: isBuiltin)

        results.append(DisplayInfo(
            displayID: displayID,
            screen: screen,
            name: screen.localizedName,
            label: label,
            widthPx: widthPx,
            heightPx: heightPx,
            scale: scale,
            refreshHz: roundFinite(hz, places: 3),
            targetMs: roundFinite(targetMs, places: 4),
            isBuiltin: isBuiltin
        ))
    }
    return results
}

private func selectDiscreteAMDDevice() -> MTLDevice? {
    let devices = MTLCopyAllDevices()
    if let amdDiscrete = devices.first(where: {
        !$0.isLowPower && !$0.isHeadless && (
            $0.name.localizedCaseInsensitiveContains("AMD") ||
            $0.name.localizedCaseInsensitiveContains("Radeon") ||
            $0.name.localizedCaseInsensitiveContains("5500")
        )
    }) {
        return amdDiscrete
    }
    if let discrete = devices.first(where: { !$0.isLowPower && !$0.isHeadless }) {
        return discrete
    }
    return MTLCreateSystemDefaultDevice()
}

private final class FrameTicket: @unchecked Sendable {
    let lock = NSLock()
    let wallTs: Double
    var hasPresented = false
    var hasCompleted = false
    var isBaseline = false
    var isDropped = false
    var isOutOfOrder = false
    var cbError = false
    var dtMs = 0.0
    var gpuCmdMs = 0.0
    var emitted = false

    init(wallTs: Double) {
        self.wallTs = wallTs
    }
}

private final class DisplayRenderer: NSObject, @unchecked Sendable {
    let info: DisplayInfo
    let windowSizePx: Int
    let window: NSWindow
    let metalLayer: CAMetalLayer
    private let commandQueue: MTLCommandQueue
    private let pipelineState: MTLRenderPipelineState
    private let writer: JsonlWriter
    private let inFlightSemaphore = DispatchSemaphore(value: 3)

    // Guarded by stateLock (never acquire ticket.lock while holding stateLock).
    private let stateLock = NSLock()
    private var prevPresentedTime: CFTimeInterval = 0.0
    private var emittedFrames: UInt64 = 0
    private var droppedFrames: UInt64 = 0
    private var skippedTicks: UInt64 = 0
    private var stopRequested = false

    private var tickCount: UInt64 = 0
    private var displayLink: CADisplayLink?
    private var linkThread: Thread?
    private var linkRunLoop: CFRunLoop?
    private let threadReady = DispatchSemaphore(value: 0)

    init?(info: DisplayInfo,
          device: MTLDevice,
          pipelineState: MTLRenderPipelineState,
          windowSizePx: Int,
          writer: JsonlWriter) {
        guard let queue = device.makeCommandQueue() else { return nil }
        self.info = info
        self.windowSizePx = windowSizePx
        self.commandQueue = queue
        self.pipelineState = pipelineState
        self.writer = writer

        let sizePt = CGFloat(windowSizePx) / info.scale
        let margin: CGFloat = 8.0
        let visible = info.screen.visibleFrame
        let origin = NSPoint(x: visible.maxX - sizePt - margin, y: visible.minY + margin)

        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: NSSize(width: sizePt, height: sizePt)),
            styleMask: [.borderless],
            backing: .buffered,
            defer: false,
            screen: info.screen
        )
        window.setFrameOrigin(origin)
        window.level = .floating
        window.isOpaque = true
        window.hasShadow = false
        window.ignoresMouseEvents = true
        window.collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle, .fullScreenAuxiliary]
        window.backgroundColor = .black

        let metalLayer = CAMetalLayer()
        metalLayer.device = device
        metalLayer.pixelFormat = .bgra8Unorm
        metalLayer.framebufferOnly = true
        metalLayer.displaySyncEnabled = true
        metalLayer.maximumDrawableCount = 3
        metalLayer.contentsScale = info.scale
        metalLayer.drawableSize = CGSize(width: windowSizePx, height: windowSizePx)
        metalLayer.isOpaque = true
        metalLayer.autoresizingMask = [.layerWidthSizable, .layerHeightSizable]

        let view = NSView(frame: NSRect(origin: .zero, size: NSSize(width: sizePt, height: sizePt)))
        metalLayer.frame = view.bounds
        // Assign layer before setting wantsLayer=true so AppKit creates a layer-hosting view.
        view.layer = metalLayer
        view.wantsLayer = true

        window.contentView = view
        window.orderFrontRegardless()

        self.window = window
        self.metalLayer = metalLayer
        super.init()
    }

    func start() {
        let link = info.screen.displayLink(target: self, selector: #selector(onDisplayLink(_:)))
        self.displayLink = link

        let thread = Thread { [weak self] in
            guard let self = self else { return }
            let rl = RunLoop.current
            self.stateLock.lock()
            self.linkRunLoop = rl.getCFRunLoop()
            self.stateLock.unlock()

            link.add(to: rl, forMode: .common)
            self.threadReady.signal()

            while true {
                self.stateLock.lock()
                let done = self.stopRequested
                self.stateLock.unlock()
                if done { break }
                _ = rl.run(mode: .default, before: Date(timeIntervalSinceNow: 0.25))
            }
            link.invalidate()
        }
        thread.name = "n2.display.\(info.displayID)"
        thread.qualityOfService = .userInteractive
        self.linkThread = thread
        thread.start()
        threadReady.wait()
    }

    func stop() {
        stateLock.lock()
        stopRequested = true
        let rl = linkRunLoop
        stateLock.unlock()
        if let rl = rl {
            CFRunLoopStop(rl)
        }
        window.orderOut(nil)
    }

    func stats() -> [String: Any] {
        stateLock.lock()
        defer { stateLock.unlock() }
        return [
            "label": info.label,
            "frames": emittedFrames,
            "dropped": droppedFrames,
            "skipped_ticks": skippedTicks,
        ]
    }

    @objc private func onDisplayLink(_ link: CADisplayLink) {
        stateLock.lock()
        let stopping = stopRequested
        if stopping {
            stateLock.unlock()
            return
        }
        tickCount &+= 1
        let frameNo = tickCount
        stateLock.unlock()

        // Non-blocking guard keeps the display-link thread responsive during GPU stalls.
        guard inFlightSemaphore.wait(timeout: .now()) == .success else {
            stateLock.lock()
            skippedTicks &+= 1
            stateLock.unlock()
            return
        }

        guard let drawable = metalLayer.nextDrawable(),
              let cmdBuf = commandQueue.makeCommandBuffer() else {
            inFlightSemaphore.signal()
            stateLock.lock()
            skippedTicks &+= 1
            stateLock.unlock()
            return
        }

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = drawable.texture
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.06, green: 0.07, blue: 0.09, alpha: 1.0)

        guard let encoder = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) else {
            inFlightSemaphore.signal()
            stateLock.lock()
            skippedTicks &+= 1
            stateLock.unlock()
            return
        }

        let phase = Float(frameNo % 120) / 120.0
        var uniforms = ProbeUniforms(
            barX: 0.0,
            barWidth: max(0.02, phase),
            barHeight: 4.0 / Float(windowSizePx),
            huePhase: Float(frameNo) * 0.12
        )
        encoder.setRenderPipelineState(pipelineState)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<ProbeUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<ProbeUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        encoder.endEncoding()

        let ticket = FrameTicket(wallTs: wallNow())

        drawable.addPresentedHandler { [weak self] d in
            guard let self = self else { return }
            let pt = d.presentedTime
            let presentWall = wallNow()

            var isBaseline = false
            var isDropped = false
            var isOutOfOrder = false
            var dtMs = 0.0

            self.stateLock.lock()
            if pt <= 0.0 || !pt.isFinite {
                isDropped = true
                self.droppedFrames &+= 1
            } else if self.prevPresentedTime == 0.0 {
                self.prevPresentedTime = pt
                isBaseline = true
            } else if pt > self.prevPresentedTime {
                dtMs = (pt - self.prevPresentedTime) * 1000.0
                self.prevPresentedTime = pt
                self.emittedFrames &+= 1
            } else {
                isOutOfOrder = true
            }
            self.stateLock.unlock()

            var shouldEmit = false
            ticket.lock.lock()
            ticket.hasPresented = true
            ticket.isBaseline = isBaseline
            ticket.isDropped = isDropped
            ticket.isOutOfOrder = isOutOfOrder
            ticket.dtMs = dtMs
            if ticket.hasCompleted && !ticket.emitted {
                ticket.emitted = true
                shouldEmit = true
            }
            ticket.lock.unlock()

            if shouldEmit {
                self.emitTicket(ticket, ts: presentWall)
            }
        }

        cmdBuf.addCompletedHandler { [weak self] cb in
            guard let self = self else { return }
            self.inFlightSemaphore.signal()

            let gpuMs: Double
            if cb.gpuStartTime > 0.0 && cb.gpuEndTime >= cb.gpuStartTime {
                gpuMs = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
            } else {
                gpuMs = 0.0
            }
            let cbErr = (cb.status == .error)

            var shouldEmit = false
            ticket.lock.lock()
            ticket.hasCompleted = true
            ticket.gpuCmdMs = gpuMs
            ticket.cbError = cbErr
            if ticket.hasPresented && !ticket.emitted {
                ticket.emitted = true
                shouldEmit = true
            }
            ticket.lock.unlock()

            if shouldEmit {
                self.emitTicket(ticket, ts: wallNow())
            }
        }

        cmdBuf.present(drawable)
        cmdBuf.commit()
    }

    private func emitTicket(_ ticket: FrameTicket, ts: Double) {
        if ticket.isBaseline || ticket.isOutOfOrder {
            return
        }
        if ticket.isDropped {
            var ev: [String: Any] = [
                "type": "frame_dropped",
                "ts": ts,
                "display_id": Int64(info.displayID),
                "label": info.label,
                "target_ms": info.targetMs,
                "gpu_cmd_ms": roundFinite(ticket.gpuCmdMs, places: 4),
            ]
            if ticket.cbError { ev["cb_error"] = true }
            writer.emit(ev)
            return
        }
        var ev: [String: Any] = [
            "type": "frame",
            "ts": ts,
            "display_id": Int64(info.displayID),
            "label": info.label,
            "dt_ms": roundFinite(ticket.dtMs, places: 4),
            "target_ms": info.targetMs,
            "gpu_cmd_ms": roundFinite(ticket.gpuCmdMs, places: 4),
        ]
        if ticket.cbError { ev["cb_error"] = true }
        writer.emit(ev)
    }
}

private final class ProbeController {
    private let config: ProbeConfig
    private let writer = JsonlWriter()
    private let startMono = CFAbsoluteTimeGetCurrent()
    private var renderers: [DisplayRenderer] = []
    private var wsTimer: DispatchSourceTimer?
    private var durationTimer: DispatchSourceTimer?
    private var termSource: DispatchSourceSignal?
    private var intSource: DispatchSourceSignal?
    private let wsQueue = DispatchQueue(label: "n2.probe.ws_rtt", qos: .userInteractive)
    private let wsCountLock = NSLock()
    private var wsRttCount: UInt64 = 0
    private var stopped = false

    init(config: ProbeConfig) {
        self.config = config
    }

    func start() {
        let displays = enumerateDisplays()
        let cgOnline = onlineDisplayCount()

        if !config.allowSingleDisplay && displays.count < 2 {
            fputs(
                "ERROR: dual displays required (found \(displays.count) NSScreen(s), \(cgOnline) online CGDisplay(s)). Pass --allow-single-display to override.\n",
                stderr
            )
            exit(1)
        }
        guard !displays.isEmpty else {
            fputs("ERROR: no displays found via NSScreen.screens\n", stderr)
            exit(1)
        }

        guard let device = selectDiscreteAMDDevice() else {
            fputs("ERROR: no Metal device available\n", stderr)
            exit(1)
        }

        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: probeShaderSource, options: nil)
        } catch {
            fputs("ERROR: failed to compile probe Metal shader: \(error)\n", stderr)
            exit(1)
        }
        guard let vs = library.makeFunction(name: "probe_vs"),
              let fs = library.makeFunction(name: "probe_fs") else {
            fputs("ERROR: failed to load probe shader entry points\n", stderr)
            exit(1)
        }

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vs
        desc.fragmentFunction = fs
        desc.colorAttachments[0].pixelFormat = .bgra8Unorm

        let pipelineState: MTLRenderPipelineState
        do {
            pipelineState = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            fputs("ERROR: failed to create probe render pipeline: \(error)\n", stderr)
            exit(1)
        }

        var displayMeta: [[String: Any]] = []
        for info in displays {
            guard let renderer = DisplayRenderer(
                info: info,
                device: device,
                pipelineState: pipelineState,
                windowSizePx: config.windowSizePx,
                writer: writer
            ) else {
                fputs("ERROR: failed to create command queue for display \(info.displayID)\n", stderr)
                exit(1)
            }
            renderers.append(renderer)
            displayMeta.append([
                "display_id": Int64(info.displayID),
                "name": info.name,
                "label": info.label,
                "width_px": info.widthPx,
                "height_px": info.heightPx,
                "scale": roundFinite(Double(info.scale), places: 2),
                "refresh_hz": info.refreshHz,
                "target_ms": info.targetMs,
                "is_builtin": info.isBuiltin,
            ])
        }

        writer.emit([
            "type": "init",
            "ts": wallNow(),
            "device": device.name,
            "device_registry_id": device.registryID,
            "device_is_low_power": device.isLowPower,
            "device_is_headless": device.isHeadless,
            "display_count": displays.count,
            "online_display_count": cgOnline,
            "window_size_px": config.windowSizePx,
            "ws_interval_ms": config.wsIntervalMs,
            "displays": displayMeta,
        ])

        installSignalHandlers()
        startWsRttTimer()
        for renderer in renderers {
            renderer.start()
        }

        if config.durationSec > 0.0 {
            let timer = DispatchSource.makeTimerSource(queue: .main)
            timer.schedule(deadline: .now() + config.durationSec)
            timer.setEventHandler { [weak self] in
                self?.shutdown(reason: "duration")
            }
            durationTimer = timer
            timer.resume()
        }
    }

    private func startWsRttTimer() {
        let timer = DispatchSource.makeTimerSource(queue: wsQueue)
        timer.schedule(
            deadline: .now(),
            repeating: .milliseconds(config.wsIntervalMs),
            leeway: .milliseconds(2)
        )
        timer.setEventHandler { [weak self] in
            guard let self = self else { return }
            let t0 = CFAbsoluteTimeGetCurrent()
            _ = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            let rttMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let ts = wallNow()

            self.wsCountLock.lock()
            self.wsRttCount &+= 1
            self.wsCountLock.unlock()

            self.writer.emit([
                "type": "ws_rtt",
                "ts": ts,
                "rtt_ms": roundFinite(rttMs, places: 4),
            ])
        }
        wsTimer = timer
        timer.resume()
    }

    private func installSignalHandlers() {
        signal(SIGTERM, SIG_IGN)
        signal(SIGINT, SIG_IGN)

        let term = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        term.setEventHandler { [weak self] in
            self?.shutdown(reason: "signal")
        }
        termSource = term
        term.resume()

        let intr = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        intr.setEventHandler { [weak self] in
            self?.shutdown(reason: "signal")
        }
        intSource = intr
        intr.resume()
    }

    private func shutdown(reason: String) {
        guard !stopped else { return }
        stopped = true

        durationTimer?.cancel()
        durationTimer = nil
        wsTimer?.cancel()
        wsTimer = nil
        termSource?.cancel()
        intSource?.cancel()

        var perDisplay: [String: Any] = [:]
        for renderer in renderers {
            renderer.stop()
            perDisplay[String(renderer.info.displayID)] = renderer.stats()
        }

        wsCountLock.lock()
        let rttCount = wsRttCount
        wsCountLock.unlock()

        writer.emit([
            "type": "stop",
            "ts": wallNow(),
            "reason": reason,
            "duration_s": roundFinite(CFAbsoluteTimeGetCurrent() - startMono, places: 3),
            "ws_rtt_count": rttCount,
            "displays": perDisplay,
        ])
        fflush(stdout)
        exit(0)
    }
}

private let config = parseArgs()
let app = NSApplication.shared
app.setActivationPolicy(.accessory)

private let controller = ProbeController(config: config)
controller.start()
app.run()
