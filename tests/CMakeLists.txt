add_executable(test-rope-flux test-rope-flux.cpp)
target_link_libraries(test-rope-flux PRIVATE ggml)
foreach (backend ggml-cpu ggml-cuda ggml-vulkan ggml-metal)
    if (TARGET ${backend})
        if (GGML_BACKEND_DL)
            add_dependencies(test-rope-flux ${backend})
        else()
            target_link_libraries(test-rope-flux PRIVATE ${backend})
        endif()
    endif()
endforeach()
add_test(NAME test-rope-flux COMMAND test-rope-flux)

add_executable(test-mul-mat-convrot test-mul-mat-convrot.cpp)
target_link_libraries(test-mul-mat-convrot PRIVATE ggml)
if (NOT GGML_BACKEND_DL)
    target_link_libraries(test-mul-mat-convrot PRIVATE ggml-cpu)
else()
    add_dependencies(test-mul-mat-convrot ggml-cpu)
endif()

add_test(NAME test-mul-mat-convrot COMMAND test-mul-mat-convrot)

# ConvRot via rotation op + standard quantized matmul; runs on every registered backend
add_executable(test-convrot test-convrot.cpp)
target_link_libraries(test-convrot PRIVATE ggml)
foreach (backend ggml-cpu ggml-cuda ggml-vulkan ggml-metal)
    if (TARGET ${backend})
        if (GGML_BACKEND_DL)
            add_dependencies(test-convrot ${backend})
        else()
            target_link_libraries(test-convrot PRIVATE ${backend})
        endif()
    endif()
endforeach()
add_test(NAME test-convrot COMMAND test-convrot)

add_executable(test-diffusion-batch-ops test-diffusion-batch-ops.cpp)
target_link_libraries(test-diffusion-batch-ops PRIVATE ggml)
foreach (backend ggml-cpu ggml-cuda ggml-vulkan ggml-metal ggml-opencl)
    if (TARGET ${backend})
        if (GGML_BACKEND_DL)
            add_dependencies(test-diffusion-batch-ops ${backend})
        else()
            target_link_libraries(test-diffusion-batch-ops PRIVATE ${backend})
        endif()
    endif()
endforeach()
add_test(NAME test-diffusion-batch-ops COMMAND test-diffusion-batch-ops)

add_executable(test-mul-mat-convrot-h256-hint test-mul-mat-convrot-h256-hint.cpp)
target_link_libraries(test-mul-mat-convrot-h256-hint PRIVATE ggml)
if (NOT GGML_BACKEND_DL)
    target_link_libraries(test-mul-mat-convrot-h256-hint PRIVATE ggml-cpu)
else()
    add_dependencies(test-mul-mat-convrot-h256-hint ggml-cpu)
endif()
add_test(NAME test-mul-mat-convrot-h256-hint COMMAND test-mul-mat-convrot-h256-hint)

if (TARGET ggml-cuda)
    add_executable(test-mul-mat-convrot-h256-hint-cuda test-mul-mat-convrot-h256-hint.cpp)
    target_compile_definitions(test-mul-mat-convrot-h256-hint-cuda PRIVATE GGML_TEST_CONVROT_H256_CUDA)
    target_link_libraries(test-mul-mat-convrot-h256-hint-cuda PRIVATE ggml)
    if (NOT GGML_BACKEND_DL)
        target_link_libraries(test-mul-mat-convrot-h256-hint-cuda PRIVATE ggml-cuda)
    else()
        add_dependencies(test-mul-mat-convrot-h256-hint-cuda ggml-cuda)
    endif()
    add_test(NAME test-mul-mat-convrot-h256-hint-cuda COMMAND test-mul-mat-convrot-h256-hint-cuda)
    set_tests_properties(test-mul-mat-convrot-h256-hint-cuda PROPERTIES SKIP_RETURN_CODE 77)
endif()

if (TARGET ggml-metal)
    add_executable(test-mul-mat-convrot-metal test-mul-mat-convrot-metal.cpp)
    target_link_libraries(test-mul-mat-convrot-metal PRIVATE ggml)
    if (NOT GGML_BACKEND_DL)
        target_link_libraries(test-mul-mat-convrot-metal PRIVATE ggml-metal)
    else()
        add_dependencies(test-mul-mat-convrot-metal ggml-metal)
    endif()
    add_test(NAME test-mul-mat-convrot-metal COMMAND test-mul-mat-convrot-metal)
    add_executable(test-mul-mat-convrot-metal-compat test-mul-mat-convrot-gpu.cpp)
    target_compile_definitions(test-mul-mat-convrot-metal-compat PRIVATE GGML_TEST_CONVROT_METAL)
    target_link_libraries(test-mul-mat-convrot-metal-compat PRIVATE ggml)
    if (NOT GGML_BACKEND_DL)
        target_link_libraries(test-mul-mat-convrot-metal-compat PRIVATE ggml-metal)
    else()
        add_dependencies(test-mul-mat-convrot-metal-compat ggml-metal)
    endif()
    add_test(NAME test-mul-mat-convrot-metal-compat COMMAND test-mul-mat-convrot-metal-compat)
endif()

if (TARGET ggml-cuda)
    add_executable(test-mul-mat-convrot-cuda test-mul-mat-convrot-gpu.cpp)
    target_compile_definitions(test-mul-mat-convrot-cuda PRIVATE GGML_TEST_CONVROT_CUDA)
    target_link_libraries(test-mul-mat-convrot-cuda PRIVATE ggml)
    if (NOT GGML_BACKEND_DL)
        target_link_libraries(test-mul-mat-convrot-cuda PRIVATE ggml-cuda)
    else()
        add_dependencies(test-mul-mat-convrot-cuda ggml-cuda)
    endif()
    add_test(NAME test-mul-mat-convrot-cuda COMMAND test-mul-mat-convrot-cuda)
endif()

if (TARGET ggml-cuda)
    get_target_property(ggml_cuda_definitions ggml-cuda COMPILE_DEFINITIONS)
endif()

if (TARGET ggml-cuda AND "GGML_CUDA_H3_FLASH_ATTN" IN_LIST ggml_cuda_definitions)
    add_executable(test-cuda-h3-attention test-cuda-h3-attention.cpp)
    target_link_libraries(test-cuda-h3-attention PRIVATE ggml)
    if (GGML_BACKEND_DL)
        add_dependencies(test-cuda-h3-attention ggml-cuda)
    else()
        target_link_libraries(test-cuda-h3-attention PRIVATE ggml-cuda)
    endif()
    add_test(NAME test-cuda-h3-attention-ggml
        COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_H3_FLASH_ATTN
            $<TARGET_FILE:test-cuda-h3-attention>)
    set_tests_properties(test-cuda-h3-attention-ggml PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME test-cuda-h3-attention-flash
        COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_DISABLE_FUSION
            GGML_CUDA_H3_FLASH_ATTN=1
            $<TARGET_FILE:test-cuda-h3-attention> --flash)
    set_tests_properties(test-cuda-h3-attention-flash PROPERTIES
        ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1" SKIP_RETURN_CODE 77)
    if (GGML_CUDA_GRAPHS)
        add_test(NAME test-cuda-h3-attention-graphs
            COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_DISABLE_GRAPHS --unset=GGML_CUDA_DISABLE_FUSION
                GGML_CUDA_H3_FLASH_ATTN=1 $<TARGET_FILE:test-cuda-h3-attention> --graphs)
        set_tests_properties(test-cuda-h3-attention-graphs PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

if (TARGET ggml-cuda AND NOT GGML_CUDA_FORCE_MMQ AND NOT GGML_CUDA_FORCE_CUBLAS)
    add_executable(test-cuda-h3-projection test-cuda-h3-projection.cpp)
    target_link_libraries(test-cuda-h3-projection PRIVATE ggml)
    if (GGML_BACKEND_DL)
        add_dependencies(test-cuda-h3-projection ggml-cuda)
    else()
        target_link_libraries(test-cuda-h3-projection PRIVATE ggml-cuda)
    endif()

    foreach(projection RANGE 0 3)
        add_test(NAME test-cuda-h3-projection-${projection}
            COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE
                GGML_CUDA_H3_BF16_PROJECTIONS=1 $<TARGET_FILE:test-cuda-h3-projection> ${projection} bf16)
        set_tests_properties(test-cuda-h3-projection-${projection} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    add_test(NAME test-cuda-h3-projection-unset
        COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE --unset=GGML_CUDA_H3_BF16_PROJECTIONS
            $<TARGET_FILE:test-cuda-h3-projection> 3 off)
    add_test(NAME test-cuda-h3-projection-f32-op
        COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE
            GGML_CUDA_H3_BF16_PROJECTIONS=1 $<TARGET_FILE:test-cuda-h3-projection> 3 f32-op)
    set_tests_properties(test-cuda-h3-projection-unset test-cuda-h3-projection-f32-op PROPERTIES SKIP_RETURN_CODE 77)
    foreach(precision IN ITEMS AUTO Auto FP32 FP16 BF16)
        if (precision STREQUAL "AUTO" OR precision STREQUAL "Auto")
            set(expected bf16)
        else()
            set(expected off)
        endif()
        add_test(NAME test-cuda-h3-projection-override-${precision}
            COMMAND ${CMAKE_COMMAND} -E env GGML_CUDA_H3_BF16_PROJECTIONS=1 GGML_CUDA_CUBLAS_COMPUTE_TYPE=${precision}
                $<TARGET_FILE:test-cuda-h3-projection> 3 ${expected})
        set_tests_properties(test-cuda-h3-projection-override-${precision} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    add_test(NAME test-cuda-h3-projection-padded
        COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE
            GGML_CUDA_H3_BF16_PROJECTIONS=1 GGML_CUDA_DISABLE_GRAPHS=1 $<TARGET_FILE:test-cuda-h3-projection> 3 padded)
    set_tests_properties(test-cuda-h3-projection-padded PROPERTIES SKIP_RETURN_CODE 77)

    if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND NOT GGML_CUDA_NO_VMM)
        find_package(CUDAToolkit REQUIRED)
        add_library(test-cuda-h3-projection-oom SHARED test-cuda-h3-projection-oom.cpp)
        target_include_directories(test-cuda-h3-projection-oom PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(test-cuda-h3-projection-oom PRIVATE ${CMAKE_DL_LIBS})
        add_dependencies(test-cuda-h3-projection test-cuda-h3-projection-oom)
        foreach(reservation RANGE 1 2)
            add_test(NAME test-cuda-h3-projection-oom-${reservation}
                COMMAND ${CMAKE_COMMAND} -E env --unset=GGML_CUDA_CUBLAS_COMPUTE_TYPE --unset=GGML_CUDA_TEST_VMM_RESERVE_FAIL
                    GGML_CUDA_H3_BF16_PROJECTIONS=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_TEST_H3_SCRATCH_RESERVATION=${reservation}
                    LD_PRELOAD=$<TARGET_FILE:test-cuda-h3-projection-oom> $<TARGET_FILE:test-cuda-h3-projection> 3 fallback)
            set_tests_properties(test-cuda-h3-projection-oom-${reservation} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
    endif()
endif()

if (TARGET ggml-vulkan)
    add_executable(test-mul-mat-convrot-vulkan test-mul-mat-convrot-gpu.cpp)
    target_compile_definitions(test-mul-mat-convrot-vulkan PRIVATE GGML_TEST_CONVROT_VULKAN)
    target_link_libraries(test-mul-mat-convrot-vulkan PRIVATE ggml)
    if (NOT GGML_BACKEND_DL)
        target_link_libraries(test-mul-mat-convrot-vulkan PRIVATE ggml-vulkan)
    else()
        add_dependencies(test-mul-mat-convrot-vulkan ggml-vulkan)
    endif()
    add_test(NAME test-mul-mat-convrot-vulkan COMMAND test-mul-mat-convrot-vulkan)
endif()

# QVAC-23763: backend loader checks that need no GPU. Two stub modules stand in
# for CUDA modules: zero-score rejection, attempted-path dedupe and the
# GGML_DISABLE_CUDA guard. Without GGML_BACKEND_DL the loader is compiled out.
if (GGML_BACKEND_DL AND NOT EMSCRIPTEN)
    foreach (stub IN ITEMS zero ok failed)
        string(TOUPPER ${stub} stub_upper)
        add_library(test-backend-loader-stub-${stub} MODULE test-backend-loader-stub.cpp)
        target_include_directories(test-backend-loader-stub-${stub} PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(test-backend-loader-stub-${stub} PRIVATE ggml-base)
        target_compile_definitions(test-backend-loader-stub-${stub} PRIVATE STUB_NAME="STUB_${stub_upper}")
    endforeach()
    target_compile_definitions(test-backend-loader-stub-zero PRIVATE STUB_SCORE=0)
    target_compile_definitions(test-backend-loader-stub-ok   PRIVATE STUB_SCORE=5)

    target_compile_definitions(test-backend-loader-stub-failed PRIVATE STUB_SCORE=10 STUB_FAIL_INIT)
    add_executable(test-backend-loader test-backend-loader.cpp)
    target_link_libraries(test-backend-loader PRIVATE ggml)
    add_test(NAME test-backend-loader COMMAND test-backend-loader)
    add_dependencies(test-backend-loader test-backend-loader-stub-failed)
    add_dependencies(test-backend-loader test-backend-loader-stub-zero test-backend-loader-stub-ok)
    target_compile_definitions(test-backend-loader PRIVATE
        STUB_FAILED_PATH="$<TARGET_FILE:test-backend-loader-stub-failed>"
        STUB_ZERO_PATH="$<TARGET_FILE:test-backend-loader-stub-zero>"
        STUB_OK_PATH="$<TARGET_FILE:test-backend-loader-stub-ok>")
    set_tests_properties(test-backend-loader PROPERTIES SKIP_RETURN_CODE 77)

    # Windows only: a third stub imports a DLL built outside the executable's
    # directory, so it loads only when the loader adds %CUDA_PATH%\bin\x64.
    if (WIN32)
        add_library(test-backend-loader-dep SHARED test-backend-loader-dep.cpp)
        set_target_properties(test-backend-loader-dep PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/loader-dep)
        add_library(test-backend-loader-stub-dep MODULE test-backend-loader-stub.cpp)
        target_include_directories(test-backend-loader-stub-dep PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(test-backend-loader-stub-dep PRIVATE ggml-base test-backend-loader-dep)
        target_compile_definitions(test-backend-loader-stub-dep PRIVATE STUB_NAME="STUB_DEP" STUB_SCORE_FROM_DEP)
        add_dependencies(test-backend-loader test-backend-loader-stub-dep)
        target_compile_definitions(test-backend-loader PRIVATE
            STUB_DEP_PATH="$<TARGET_FILE:test-backend-loader-stub-dep>"
            DEP_DLL_PATH="$<TARGET_FILE:test-backend-loader-dep>")
    endif()
endif()


if (TARGET ggml-cuda)
    add_executable(test-cuda-arch-registration test-cuda-arch-registration.cpp)
    target_link_libraries(test-cuda-arch-registration PRIVATE ggml)
    if (GGML_BACKEND_DL)
        add_dependencies(test-cuda-arch-registration ggml-cuda)
    else()
        target_link_libraries(test-cuda-arch-registration PRIVATE ggml-cuda)
    endif()
    add_test(NAME test-cuda-arch-registration COMMAND test-cuda-arch-registration)
    add_test(NAME test-cuda-arch-registration-virtual COMMAND test-cuda-arch-registration)
    add_test(NAME test-cuda-arch-registration-skip COMMAND test-cuda-arch-registration)
    set_tests_properties(test-cuda-arch-registration test-cuda-arch-registration-virtual
        test-cuda-arch-registration-skip PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(test-cuda-arch-registration-virtual PROPERTIES ENVIRONMENT "GGML_CUDA_DEVICES=4")
    set_tests_properties(test-cuda-arch-registration-skip PROPERTIES ENVIRONMENT "GGML_CUDA_TEST_SKIP_DEVICES=0")
    if (NOT GGML_CUDA_NO_VMM)
        find_package(CUDAToolkit REQUIRED)
        add_executable(test-cuda-vmm-fallback test-cuda-vmm-fallback.cpp)
        target_link_libraries(test-cuda-vmm-fallback PRIVATE ggml CUDA::cuda_driver)
        if (GGML_BACKEND_DL)
            add_dependencies(test-cuda-vmm-fallback ggml-cuda)
        else()
            target_link_libraries(test-cuda-vmm-fallback PRIVATE ggml-cuda)
        endif()
        add_test(NAME test-cuda-vmm-fallback COMMAND test-cuda-vmm-fallback)
        set_tests_properties(test-cuda-vmm-fallback PROPERTIES
            ENVIRONMENT "GGML_CUDA_TEST_VMM_RESERVE_FAIL=1" SKIP_RETURN_CODE 77)
    endif()
endif()
