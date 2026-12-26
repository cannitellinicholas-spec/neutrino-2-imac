#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

static void print_escaped(const char* s) {
    putchar('"');
    for (; *s; ++s) {
        if (*s == '"' || *s == '\\') putchar('\\');
        if (*s >= 0x20) putchar(*s);
    }
    putchar('"');
}

int main() {
    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "probe_vk_5500xt";
    appInfo.applicationVersion = 1;
    appInfo.apiVersion = VK_API_VERSION_1_3;

    uint32_t instExtCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &instExtCount, nullptr);
    std::vector<VkExtensionProperties> instExts(instExtCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &instExtCount, instExts.data());

    std::vector<const char*> enableInstExts;
    bool hasPortabilityEnum = false;
    for (const auto& e : instExts) {
        if (strcmp(e.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0) {
            enableInstExts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            hasPortabilityEnum = true;
        }
        if (strcmp(e.extensionName, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME) == 0) {
            enableInstExts.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
        }
    }

    VkInstanceCreateInfo instInfo{};
    instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instInfo.pApplicationInfo = &appInfo;
    instInfo.enabledExtensionCount = (uint32_t)enableInstExts.size();
    instInfo.ppEnabledExtensionNames = enableInstExts.data();
    if (hasPortabilityEnum) {
        instInfo.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }

    VkInstance inst = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&instInfo, nullptr, &inst);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed: %d\n", (int)res);
        return 1;
    }

    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(inst, &devCount, nullptr);
    std::vector<VkPhysicalDevice> devs(devCount);
    vkEnumeratePhysicalDevices(inst, &devCount, devs.data());

    printf("{\n  \"instance_extensions\": [");
    for (size_t i = 0; i < instExts.size(); ++i) {
        if (i) printf(", ");
        print_escaped(instExts[i].extensionName);
    }
    printf("],\n  \"devices\": [\n");

    for (uint32_t di = 0; di < devCount; ++di) {
        VkPhysicalDevice pd = devs[di];
        uint32_t extCount = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> exts(extCount);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCount, exts.data());

        auto hasExt = [&](const char* name) {
            for (const auto& e : exts) if (strcmp(e.extensionName, name) == 0) return true;
            return false;
        };

        VkPhysicalDeviceDriverProperties driverProps{};
        driverProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;

        VkPhysicalDeviceSubgroupProperties sgProps{};
        sgProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        sgProps.pNext = &driverProps;

        VkPhysicalDeviceSubgroupSizeControlProperties sgCtrlProps{};
        sgCtrlProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        sgCtrlProps.pNext = &sgProps;

        VkPhysicalDeviceVulkan13Properties v13Props{};
        v13Props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        v13Props.pNext = &sgCtrlProps;

        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &v13Props;
        vkGetPhysicalDeviceProperties2(pd, &props2);

        VkPhysicalDeviceVulkan13Features v13Feat{};
        v13Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

        VkPhysicalDeviceVulkan12Features v12Feat{};
        v12Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        v12Feat.pNext = &v13Feat;

        VkPhysicalDeviceVulkan11Features v11Feat{};
        v11Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        v11Feat.pNext = &v12Feat;

        VkPhysicalDeviceSubgroupSizeControlFeatures sgCtrlFeat{};
        sgCtrlFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        sgCtrlFeat.pNext = &v11Feat;

        VkPhysicalDeviceShaderIntegerDotProductFeatures idpFeat{};
        idpFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        idpFeat.pNext = &sgCtrlFeat;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmFeat{};
        cmFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        cmFeat.pNext = &idpFeat;

        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.pNext = hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) ? (void*)&cmFeat : (void*)&idpFeat;
        vkGetPhysicalDeviceFeatures2(pd, &feat2);

        VkPhysicalDeviceMemoryBudgetPropertiesEXT memBudget{};
        memBudget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 memProps2{};
        memProps2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        bool hasMemBudget = hasExt(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        if (hasMemBudget) memProps2.pNext = &memBudget;
        vkGetPhysicalDeviceMemoryProperties2(pd, &memProps2);

        const auto& p = props2.properties;
        const auto& l = p.limits;
        printf("    {\n");
        printf("      \"name\": "); print_escaped(p.deviceName); printf(",\n");
        printf("      \"device_type\": %u,\n", (unsigned)p.deviceType);
        printf("      \"vendor_id\": \"0x%04x\",\n", p.vendorID);
        printf("      \"device_id\": \"0x%04x\",\n", p.deviceID);
        printf("      \"api_version\": \"%u.%u.%u\",\n",
               VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));
        printf("      \"driver_name\": "); print_escaped(driverProps.driverName); printf(",\n");
        printf("      \"driver_info\": "); print_escaped(driverProps.driverInfo); printf(",\n");
        printf("      \"driver_version\": \"0x%08x\",\n", p.driverVersion);
        printf("      \"limits\": {\n");
        printf("        \"maxStorageBufferRange\": %llu,\n", (unsigned long long)l.maxStorageBufferRange);
        printf("        \"maxUniformBufferRange\": %llu,\n", (unsigned long long)l.maxUniformBufferRange);
        printf("        \"maxPushConstantsSize\": %u,\n", l.maxPushConstantsSize);
        printf("        \"maxComputeSharedMemorySize\": %u,\n", l.maxComputeSharedMemorySize);
        printf("        \"maxComputeWorkGroupInvocations\": %u,\n", l.maxComputeWorkGroupInvocations);
        printf("        \"maxComputeWorkGroupSize\": [%u, %u, %u],\n",
               l.maxComputeWorkGroupSize[0], l.maxComputeWorkGroupSize[1], l.maxComputeWorkGroupSize[2]);
        printf("        \"maxMemoryAllocationCount\": %u,\n", l.maxMemoryAllocationCount);
        printf("        \"minStorageBufferOffsetAlignment\": %llu\n", (unsigned long long)l.minStorageBufferOffsetAlignment);
        printf("      },\n");
        printf("      \"subgroups\": {\n");
        printf("        \"subgroupSize\": %u,\n", sgProps.subgroupSize);
        printf("        \"supportedStages\": \"0x%x\",\n", sgProps.supportedStages);
        printf("        \"supportedOperations\": \"0x%x\",\n", sgProps.supportedOperations);
        printf("        \"quadOperationsInAllStages\": %s,\n", sgProps.quadOperationsInAllStages ? "true" : "false");
        printf("        \"minSubgroupSize\": %u,\n", sgCtrlProps.minSubgroupSize);
        printf("        \"maxSubgroupSize\": %u,\n", sgCtrlProps.maxSubgroupSize);
        printf("        \"maxComputeWorkgroupSubgroups\": %u,\n", sgCtrlProps.maxComputeWorkgroupSubgroups);
        printf("        \"requiredSubgroupSizeStages\": \"0x%x\",\n", sgCtrlProps.requiredSubgroupSizeStages);
        printf("        \"subgroupSizeControl_feat\": %s,\n", sgCtrlFeat.subgroupSizeControl ? "true" : "false");
        printf("        \"computeFullSubgroups_feat\": %s,\n", sgCtrlFeat.computeFullSubgroups ? "true" : "false");
        printf("        \"op_basic\": %s,\n", (sgProps.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) ? "true" : "false");
        printf("        \"op_vote\": %s,\n", (sgProps.supportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT) ? "true" : "false");
        printf("        \"op_arithmetic\": %s,\n", (sgProps.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ? "true" : "false");
        printf("        \"op_ballot\": %s,\n", (sgProps.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) ? "true" : "false");
        printf("        \"op_shuffle\": %s,\n", (sgProps.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) ? "true" : "false");
        printf("        \"op_shuffle_relative\": %s,\n", (sgProps.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) ? "true" : "false");
        printf("        \"op_clustered\": %s,\n", (sgProps.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) ? "true" : "false");
        printf("        \"op_quad\": %s\n", (sgProps.supportedOperations & VK_SUBGROUP_FEATURE_QUAD_BIT) ? "true" : "false");
        printf("      },\n");
        printf("      \"integer_dot_product\": {\n");
        printf("        \"ext_present\": %s,\n", hasExt(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) ? "true" : "false");
        printf("        \"shaderIntegerDotProduct_khr\": %s,\n", idpFeat.shaderIntegerDotProduct ? "true" : "false");
        printf("        \"shaderIntegerDotProduct_v13\": %s,\n", v13Feat.shaderIntegerDotProduct ? "true" : "false");
        printf("        \"signed4x8_accel\": %s,\n", v13Props.integerDotProduct4x8BitPackedSignedAccelerated ? "true" : "false");
        printf("        \"unsigned4x8_accel\": %s,\n", v13Props.integerDotProduct4x8BitPackedUnsignedAccelerated ? "true" : "false");
        printf("        \"mixed4x8_accel\": %s,\n", v13Props.integerDotProduct4x8BitPackedMixedSignednessAccelerated ? "true" : "false");
        printf("        \"accum_sat_signed4x8_accel\": %s,\n", v13Props.integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated ? "true" : "false");
        printf("        \"accum_sat_mixed4x8_accel\": %s\n", v13Props.integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated ? "true" : "false");
        printf("      },\n");
        printf("      \"features\": {\n");
        printf("        \"shaderFloat16\": %s,\n", v12Feat.shaderFloat16 ? "true" : "false");
        printf("        \"shaderInt8\": %s,\n", v12Feat.shaderInt8 ? "true" : "false");
        printf("        \"shaderInt16\": %s,\n", feat2.features.shaderInt16 ? "true" : "false");
        printf("        \"shaderInt64\": %s,\n", feat2.features.shaderInt64 ? "true" : "false");
        printf("        \"storageBuffer16BitAccess\": %s,\n", v11Feat.storageBuffer16BitAccess ? "true" : "false");
        printf("        \"storageBuffer8BitAccess\": %s,\n", v12Feat.storageBuffer8BitAccess ? "true" : "false");
        printf("        \"uniformAndStorageBuffer8BitAccess\": %s,\n", v12Feat.uniformAndStorageBuffer8BitAccess ? "true" : "false");
        printf("        \"shaderSubgroupExtendedTypes\": %s,\n", v12Feat.shaderSubgroupExtendedTypes ? "true" : "false");
        printf("        \"bufferDeviceAddress\": %s,\n", v12Feat.bufferDeviceAddress ? "true" : "false");
        printf("        \"cooperativeMatrix_khr\": %s,\n", hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) ? (cmFeat.cooperativeMatrix ? "true" : "false") : "false");
        printf("        \"ext_memory_budget\": %s,\n", hasMemBudget ? "true" : "false");
        printf("        \"ext_shader_subgroup_rotate\": %s,\n", hasExt("VK_KHR_shader_subgroup_rotate") ? "true" : "false");
        printf("        \"ext_maintenance4\": %s,\n", hasExt(VK_KHR_MAINTENANCE_4_EXTENSION_NAME) ? "true" : "false");
        printf("        \"ext_push_descriptor\": %s,\n", hasExt(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) ? "true" : "false");
        printf("        \"ext_16bit_storage\": %s,\n", hasExt(VK_KHR_16BIT_STORAGE_EXTENSION_NAME) ? "true" : "false");
        printf("        \"ext_8bit_storage\": %s,\n", hasExt(VK_KHR_8BIT_STORAGE_EXTENSION_NAME) ? "true" : "false");
        printf("        \"ext_shader_float16_int8\": %s,\n", hasExt(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) ? "true" : "false");
        printf("        \"ext_float_controls\": %s,\n", hasExt(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME) ? "true" : "false");
        printf("        \"ext_pipeline_robustness\": %s\n", hasExt("VK_EXT_pipeline_robustness") ? "true" : "false");
        printf("      },\n");
        printf("      \"memory_heaps\": [\n");
        const auto& mp = memProps2.memoryProperties;
        for (uint32_t hi = 0; hi < mp.memoryHeapCount; ++hi) {
            printf("        {\"index\": %u, \"size_bytes\": %llu, \"size_mib\": %.1f, \"device_local\": %s",
                   hi, (unsigned long long)mp.memoryHeaps[hi].size,
                   mp.memoryHeaps[hi].size / (1024.0 * 1024.0),
                   (mp.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "true" : "false");
            if (hasMemBudget) {
                printf(", \"budget_bytes\": %llu, \"usage_bytes\": %llu, \"budget_mib\": %.1f, \"usage_mib\": %.1f",
                       (unsigned long long)memBudget.heapBudget[hi],
                       (unsigned long long)memBudget.heapUsage[hi],
                       memBudget.heapBudget[hi] / (1024.0 * 1024.0),
                       memBudget.heapUsage[hi] / (1024.0 * 1024.0));
            }
            printf("}%s\n", hi + 1 < mp.memoryHeapCount ? "," : "");
        }
        printf("      ],\n");
        printf("      \"memory_types\": [\n");
        for (uint32_t ti = 0; ti < mp.memoryTypeCount; ++ti) {
            printf("        {\"index\": %u, \"heap\": %u, \"flags\": \"0x%x\"}%s\n",
                   ti, mp.memoryTypes[ti].heapIndex, mp.memoryTypes[ti].propertyFlags,
                   ti + 1 < mp.memoryTypeCount ? "," : "");
        }
        printf("      ],\n");
        printf("      \"device_extensions\": [");
        for (size_t i = 0; i < exts.size(); ++i) {
            if (i) printf(", ");
            print_escaped(exts[i].extensionName);
        }
        printf("]\n    }%s\n", di + 1 < devCount ? "," : "");
    }
    printf("  ]\n}\n");
    vkDestroyInstance(inst, nullptr);
    return 0;
}
