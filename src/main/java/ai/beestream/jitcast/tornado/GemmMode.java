/*
 * Copyright (c) 2026 Beestream Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package ai.beestream.jitcast.tornado;

import uk.ac.manchester.tornado.api.common.TornadoDevice;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;

/**
 * How a family's GEMMs run.
 *
 * <ul>
 *   <li>{@code TILED}: {@link Kernels#gemm}, FP32, any backend.
 *   <li>{@code BLOCKED}: {@link Kernels#gemmBlockedWide} for the largest GEMMs, {@link Kernels#gemmBlocked}
 *       from a minimum row count and {@link Kernels#gemm} below it, FP32, any backend.
 *   <li>{@code HALF}: {@link Kernels#gemmHalf}, FP16 inputs with FP32 accumulation and output, any
 *       backend.
 *   <li>{@code SIMDGROUP}: {@link Kernels#gemmSimdgroup}, FP32 on Apple's matrix units (Metal).
 *   <li>{@code CUBLAS}, {@code CUBLAS_TF32}: cuBLAS SGEMM in FP32 or TF32 (CUDA), or hipBLAS through the
 *       same tasks on the HIP backend (AMD GPUs; TF32 only where hipBLAS offers it).
 *   <li>{@code CUBLAS_FP16}: cuBLAS GemmEx with FP16 inputs, FP32 accumulation and output, on tensor
 *       cores (CUDA).
 *   <li>{@code AUTO}: {@code CUBLAS} on a CUDA or HIP device; {@code SIMDGROUP} on a Metal device that is
 *       also TornadoVM's default device (TornadoVM compiles matrix-unit kernels for its default
 *       backend: run with {@code -Dtornado.metal.priority=100}); {@code BLOCKED} elsewhere.
 * </ul>
 */
public enum GemmMode {
    AUTO, TILED, BLOCKED, HALF, SIMDGROUP, CUBLAS, CUBLAS_TF32, CUBLAS_FP16;

    /** {@code AUTO} made concrete for a device; a mode the device cannot run fails here, not in the first plan. */
    public GemmMode resolve(TornadoDevice device) {
        TornadoVMBackendType backend = device.getTornadoVMBackend();
        if (cublas() && !blasBackend(backend) || this == SIMDGROUP && backend != TornadoVMBackendType.METAL) {
            throw new IllegalArgumentException("GEMM mode " + name().toLowerCase().replace('_', '-') + " cannot run on the "
                    + backend + " device; see docs/CONFIGURATION.md");
        }
        if (this != AUTO) {
            return this;
        }
        if (blasBackend(backend)) {
            return CUBLAS;
        }
        if (device.getTornadoVMBackend() == TornadoVMBackendType.METAL && TornadoRuntimeProvider.getTornadoRuntime()
                .getDefaultDevice().getTornadoVMBackend() == TornadoVMBackendType.METAL) {
            return SIMDGROUP;
        }
        return BLOCKED;
    }

    /**
     * A backend whose devices run the cuBLAS tasks: CUDA, or HIP through TornadoVM's hipBLAS
     * providers. By name, so this compiles against a TornadoVM without the HIP backend.
     */
    static boolean blasBackend(TornadoVMBackendType backend) {
        String name = backend.name();
        return name.equals("CUDA") || name.equals("HIP");
    }

    /** Whether the GEMMs run in cuBLAS (hipBLAS on HIP), which needs the CUDA or HIP backend. */
    public boolean cublas() {
        return this == CUBLAS || this == CUBLAS_TF32 || this == CUBLAS_FP16;
    }

    /**
     * Whether the FP16 time attention with warp-level {@code mma} is the default: with
     * {@code CUBLAS_FP16} on NVIDIA tensor cores. It also runs on HIP, but slower than the FP32 kernel
     * there (Timestral-5M on a Radeon AI PRO R9700: 13.0 against 0.85 ms per forecast of 32 series).
     */
    public boolean mmaAttention(TornadoDevice device) {
        return this == CUBLAS_FP16 && device.getTornadoVMBackend() == TornadoVMBackendType.CUDA;
    }

    /** Whether the GEMM inputs are rounded below FP32 (FP16 or TF32). */
    public boolean reducedPrecision() {
        return this == HALF || this == CUBLAS_TF32 || this == CUBLAS_FP16;
    }
}
