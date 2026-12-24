package com.tape.restoration.ml

import android.content.Context
import android.os.SystemClock
import android.util.Log
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt

enum class BenchmarkCase(val title: String, val description: String) {
    FULL_GPU("Hoàn toàn trên GPU", "Mọi phép tính của mô hình chạy trên GPU."),
    PARTIAL_GPU("Một phần GPU, còn lại CPU", "Khối CNN giải mã (62% khối lượng tính) chạy trên GPU, phần mã hóa và transformer chạy trên CPU."),
    CPU("Hoàn toàn trên CPU", "Trường hợp máy không chạy được trên GPU (XNNPACK, ${cpuThreads()} luồng).")
}

class BenchmarkStats(timesMs: DoubleArray) {
    val avgMs = timesMs.average()
    val minMs = timesMs.min()
    val maxMs = timesMs.max()
    val stdMs = sqrt(timesMs.sumOf { (it - avgMs) * (it - avgMs) } / timesMs.size)
}

sealed interface BenchmarkResult {
    data class Success(
        val stats: BenchmarkStats,
        val placement: Placement,
        val loadMs: Double,
        val maxDiffVsCpu: Float?
    ) : BenchmarkResult

    data class Failure(val reason: String, val rawError: String) : BenchmarkResult
}

/** Times one 256x256 inference: 5 warm-up runs, then the mean of 50 measured runs. */
class BenchmarkRunner(private val context: Context) {

    private val input = floatBuffer(TapeSession.TENSOR_FLOATS)
    private val output = floatBuffer(TapeSession.TENSOR_FLOATS)
    private var cpuReference: FloatArray? = null

    /** @param onRun called between runs (never inside a timed run); may throw to cancel. */
    fun run(case: BenchmarkCase, onRun: (phase: String, done: Int, total: Int) -> Unit): BenchmarkResult {
        fillSyntheticImage()
        // Reference output first, so the two models are never resident at the same time.
        if (case != BenchmarkCase.CPU && cpuReference == null) {
            TapeSession.openCpu(context).use {
                it.run(input, output)
                cpuReference = readOutput()
            }
        }

        val loadStart = SystemClock.elapsedRealtimeNanos()
        val session = try {
            when (case) {
                BenchmarkCase.FULL_GPU -> TapeSession.openGpu(context, partial = false)
                BenchmarkCase.PARTIAL_GPU -> TapeSession.openGpu(context, partial = true)
                BenchmarkCase.CPU -> TapeSession.openCpu(context)
            }
        } catch (e: RuntimeException) {
            return failure(e)
        }
        val loadMs = (SystemClock.elapsedRealtimeNanos() - loadStart) / 1e6

        return session.use {
            try {
                repeat(WARMUP_RUNS) { i ->
                    onRun("Chạy khởi động", i, WARMUP_RUNS)
                    session.run(input, output)
                }
                val times = DoubleArray(MEASURED_RUNS)
                for (i in times.indices) {
                    onRun("Đang đo", i, MEASURED_RUNS)
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    session.run(input, output)
                    times[i] = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6
                }
                val result = readOutput()
                val reference = cpuReference
                if (case == BenchmarkCase.CPU) cpuReference = result
                BenchmarkResult.Success(
                    stats = BenchmarkStats(times),
                    placement = session.placement,
                    loadMs = loadMs,
                    maxDiffVsCpu = if (case == BenchmarkCase.CPU || reference == null) null else maxDiff(result, reference)
                )
            } catch (e: IllegalArgumentException) { // thrown by Interpreter.run when a delegate fails
                failure(e)
            }
        }
    }

    private fun failure(e: RuntimeException): BenchmarkResult.Failure {
        Log.w("BenchmarkRunner", "GPU case failed", e)
        return BenchmarkResult.Failure(TapeSession.describeGpuError(e), TapeSession.nativeMessage(e))
    }

    private fun readOutput(): FloatArray {
        output.rewind()
        return FloatArray(TapeSession.TENSOR_FLOATS).also { output.asFloatBuffer().get(it) }
    }

    private fun maxDiff(a: FloatArray, b: FloatArray): Float {
        var worst = 0f
        for (i in a.indices) {
            val d = abs(a[i] - b[i])
            if (!(d <= worst)) worst = d // also catches NaN
        }
        return worst
    }

    private fun fillSyntheticImage() {
        val floats = input.apply { rewind() }.asFloatBuffer()
        for (y in 0 until TapeSession.TILE) for (x in 0 until TapeSession.TILE) for (c in 0 until 3) {
            floats.put(0.5f + 0.3f * sin(x * 0.05f + c) + 0.2f * sin(y * 0.11f - c))
        }
    }

    companion object {
        const val WARMUP_RUNS = 5
        const val MEASURED_RUNS = 50
    }
}
