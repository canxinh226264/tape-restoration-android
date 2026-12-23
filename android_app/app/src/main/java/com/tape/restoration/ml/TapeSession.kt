package com.tape.restoration.ml

import android.content.Context
import android.util.Log
import org.tensorflow.lite.ExecutionPlan
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.gpu.GpuDelegateFactory
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

enum class ComputeMode(val label: String) {
    AUTO("Tự động"),
    FULL_GPU("GPU"),
    PARTIAL_GPU("GPU + CPU"),
    CPU("CPU")
}

/** Where the ops of the graph really ended up, measured from the interpreter's execution plan. */
data class Placement(val totalOps: Int, val gpuOps: Int) {
    val cpuOps get() = totalOps - gpuOps

    val label: String
        get() = when {
            gpuOps == 0 -> "Hoàn toàn trên CPU"
            cpuOps == 0 -> "Hoàn toàn trên GPU"
            else -> "Một phần trên GPU, còn lại trên CPU"
        }

    val detail: String
        get() = when {
            gpuOps == 0 -> "$totalOps/$totalOps phép tính trên CPU"
            cpuOps == 0 -> "$totalOps/$totalOps phép tính trên GPU"
            else -> "$gpuOps/$totalOps phép tính trên GPU, $cpuOps trên CPU"
        }
}

fun loadAssetModel(context: Context, path: String): MappedByteBuffer =
    context.assets.openFd(path).use { fd ->
        FileInputStream(fd.fileDescriptor).use {
            it.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
    }

fun floatBuffer(numFloats: Int): ByteBuffer =
    ByteBuffer.allocateDirect(numFloats * 4).order(ByteOrder.nativeOrder())

fun cpuThreads(): Int = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)

/**
 * One loaded TAPE model (FP32, NHWC [1, 256, 256, 3] -> same shape).
 *
 * The GPU delegate must run on the thread that created it (enforced by its OpenGL backend), so a
 * session has to be opened, used and closed on a single thread.
 */
class TapeSession private constructor(
    private val interpreter: Interpreter,
    private val delegate: GpuDelegate?,
    val placement: Placement
) : Closeable {

    fun run(input: ByteBuffer, output: ByteBuffer) {
        input.rewind()
        output.rewind()
        interpreter.run(input, output)
    }

    override fun close() {
        interpreter.close()
        delegate?.close()
    }

    class Opened(val session: TapeSession, val fallbackReason: String?)

    companion object {
        const val TILE = 256
        const val TENSOR_FLOATS = TILE * TILE * 3
        private const val TAG = "TapeSession"
        private const val MODEL_FULL = "models/tape_fp32_256.tflite"
        private const val MODEL_PARTIAL = "models/tape_partial_gpu_fp32_256.tflite"

        fun openCpu(context: Context): TapeSession {
            val model = loadAssetModel(context, MODEL_FULL)
            val total = countOps(model)
            return TapeSession(Interpreter(model, cpuOptions(xnnpack = true)), null, Placement(total, 0))
        }

        /** @throws RuntimeException when the GPU delegate cannot run the model on this device. */
        fun openGpu(context: Context, partial: Boolean): TapeSession {
            val model = loadAssetModel(context, if (partial) MODEL_PARTIAL else MODEL_FULL)
            val total = countOps(model)

            // XNNPACK off: every node left next to the single GPU node is then exactly one CPU op.
            val measured = openWithDelegate(model, xnnpack = false) { interpreter ->
                val planLength = ExecutionPlan.length(interpreter)
                Placement(total, gpuOps = if (planLength < total) total - planLength + 1 else 0)
            }
            check(measured.placement.gpuOps > 0) { "GPU delegate không nhận op nào của mô hình" }
            if (measured.placement.cpuOps == 0) return measured

            // CPU leftovers exist: reopen with XNNPACK so they are not timed on slow kernels.
            measured.close()
            return openWithDelegate(model, xnnpack = true) { measured.placement }
        }

        /** Opens the requested mode and falls back to the CPU instead of failing. */
        fun open(context: Context, mode: ComputeMode): Opened {
            val attempts = when (mode) {
                ComputeMode.AUTO -> listOf(false, true)
                ComputeMode.FULL_GPU -> listOf(false)
                ComputeMode.PARTIAL_GPU -> listOf(true)
                ComputeMode.CPU -> emptyList()
            }
            var reason: String? = null
            for (partial in attempts) {
                try {
                    return Opened(openGpu(context, partial), reason)
                } catch (e: RuntimeException) {
                    Log.w(TAG, "GPU open failed (partial=$partial)", e)
                    if (reason == null) reason = describeGpuError(e)
                }
            }
            return Opened(openCpu(context), reason)
        }

        private inline fun openWithDelegate(
            model: MappedByteBuffer,
            xnnpack: Boolean,
            placement: (Interpreter) -> Placement
        ): TapeSession {
            val delegate = GpuDelegate(gpuOptions())
            try {
                val interpreter = Interpreter(model, cpuOptions(xnnpack).addDelegate(delegate))
                return TapeSession(interpreter, delegate, placement(interpreter))
            } catch (e: RuntimeException) {
                delegate.close()
                throw e
            }
        }

        private fun gpuOptions(): GpuDelegateFactory.Options {
            val compat = CompatibilityList()
            val options =
                if (compat.isDelegateSupportedOnThisDevice) compat.bestOptionsForThisDevice else GpuDelegate.Options()
            compat.close()
            options.setPrecisionLossAllowed(false) // stay in FP32, no silent FP16
            options.setInferencePreference(GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED)
            return options
        }

        private fun cpuOptions(xnnpack: Boolean) =
            Interpreter.Options().setNumThreads(cpuThreads()).setUseXNNPACK(xnnpack)

        private fun countOps(model: MappedByteBuffer): Int =
            Interpreter(model, cpuOptions(xnnpack = false)).use { ExecutionPlan.length(it) }

        /** One readable sentence; the full native message goes to the log and the benchmark tab. */
        fun describeGpuError(e: Throwable): String {
            val text = e.message.orEmpty()
            if ("OpenCL" in text) return "Máy không có OpenCL, còn OpenGL ES thiếu phép tính mà mô hình này cần"
            return "GPU delegate báo lỗi: " + (text.lineSequence().firstOrNull()?.take(160) ?: e.javaClass.simpleName)
        }
    }
}
