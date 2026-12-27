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

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import java.lang.reflect.Proxy;

import org.junit.Test;

import uk.ac.manchester.tornado.api.common.TornadoDevice;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;

public class GemmModeTest {

    /** A device that only knows its backend. */
    private static TornadoDevice device(TornadoVMBackendType backend) {
        return (TornadoDevice) Proxy.newProxyInstance(TornadoDevice.class.getClassLoader(), new Class<?>[] { TornadoDevice.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("getTornadoVMBackend")) {
                        return backend;
                    }
                    throw new UnsupportedOperationException(method.getName());
                });
    }

    @Test
    public void autoUsesTheVendorLibraryOnCudaAndHip() {
        assertEquals(GemmMode.CUBLAS, GemmMode.AUTO.resolve(device(TornadoVMBackendType.CUDA)));
        assertEquals(GemmMode.CUBLAS, GemmMode.AUTO.resolve(device(TornadoVMBackendType.HIP)));
        assertEquals(GemmMode.BLOCKED, GemmMode.AUTO.resolve(device(TornadoVMBackendType.OPENCL)));
    }

    @Test
    public void tensorCoreAttentionIsTheDefaultOnCudaOnly() {
        assertTrue(GemmMode.CUBLAS_FP16.mmaAttention(device(TornadoVMBackendType.CUDA)));
        assertFalse(GemmMode.CUBLAS_FP16.mmaAttention(device(TornadoVMBackendType.HIP)));
        assertFalse(GemmMode.CUBLAS.mmaAttention(device(TornadoVMBackendType.CUDA)));
    }

    @Test
    public void libraryModesNeedCudaOrHip() {
        for (GemmMode mode : new GemmMode[] { GemmMode.CUBLAS, GemmMode.CUBLAS_TF32, GemmMode.CUBLAS_FP16 }) {
            assertEquals(mode, mode.resolve(device(TornadoVMBackendType.CUDA)));
            assertThrows(IllegalArgumentException.class, () -> mode.resolve(device(TornadoVMBackendType.OPENCL)));
            assertThrows(IllegalArgumentException.class, () -> mode.resolve(device(TornadoVMBackendType.METAL)));
        }
        assertEquals(GemmMode.CUBLAS_FP16, GemmMode.CUBLAS_FP16.resolve(device(TornadoVMBackendType.HIP)));
    }
}
