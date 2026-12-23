package com.tape.restoration.ml

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import java.nio.ByteBuffer
import kotlin.math.max

data class RestoreResult(
    val bitmap: Bitmap,
    val cols: Int,
    val rows: Int,
    val totalMs: Double,
    val inferenceMs: Double,
    val placement: Placement,
    val fallbackReason: String?
) {
    val tiles get() = cols * rows
}

/**
 * Restores an image of any size: split into overlapping 256x256 tiles, run TAPE on each tile,
 * blend the overlaps and stitch back to the exact original size.
 *
 * Only one 256-row strip is kept as floats, so a 12 MP photo needs a few tens of MB instead of
 * several hundred. Not thread-safe: call it from the single ML thread (see [TapeSession]).
 */
class TapeRestorer(private val context: Context) {

    private var opened: TapeSession.Opened? = null
    private var openedMode: ComputeMode? = null
    private val input = floatBuffer(TapeSession.TENSOR_FLOATS)
    private val output = floatBuffer(TapeSession.TENSOR_FLOATS)
    private val window = blendWindow()

    /** @param onTile called after every tile; may throw to cancel. */
    fun restore(src: Bitmap, mode: ComputeMode, onTile: (done: Int, total: Int) -> Unit = { _, _ -> }): RestoreResult {
        if (openedMode != mode) {
            close()
            opened = TapeSession.open(context, mode)
            openedMode = mode
        }

        val start = SystemClock.elapsedRealtimeNanos()
        val w = src.width
        val h = src.height
        val padW = max(w, TILE)
        val padH = max(h, TILE)
        val xs = tileStarts(padW)
        val ys = tileStarts(padH)
        val total = xs.size * ys.size

        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val color = FloatArray(padW * TILE * 3)
        val weight = FloatArray(padW * TILE)
        val tile = FloatArray(TapeSession.TENSOR_FLOATS)
        val rowPixels = IntArray(max(w, TILE))
        val outRow = IntArray(w)
        var inferenceNs = 0L
        var done = 0

        for ((row, ty) in ys.withIndex()) {
            for (tx in xs) {
                fillInput(src, tx, ty, rowPixels)
                val t0 = SystemClock.elapsedRealtimeNanos()
                infer(isFirstTile = done == 0)
                inferenceNs += SystemClock.elapsedRealtimeNanos() - t0

                output.rewind()
                output.asFloatBuffer().get(tile)
                for (y in 0 until TILE) {
                    for (x in 0 until TILE) {
                        val i = y * TILE + x
                        val o = y * padW + tx + x
                        val k = window[i]
                        color[o * 3] += tile[i * 3] * k
                        color[o * 3 + 1] += tile[i * 3 + 1] * k
                        color[o * 3 + 2] += tile[i * 3 + 2] * k
                        weight[o] += k
                    }
                }
                onTile(++done, total)
            }

            // Rows above the next tile row are final: write them out and slide the strip up.
            val finished = (if (row + 1 < ys.size) ys[row + 1] else padH) - ty
            for (y in 0 until minOf(finished, h - ty)) {
                for (x in 0 until w) {
                    val o = y * padW + x
                    val k = 1f / weight[o]
                    outRow[x] = (0xFF shl 24) or
                        (toByte(color[o * 3] * k) shl 16) or
                        (toByte(color[o * 3 + 1] * k) shl 8) or
                        toByte(color[o * 3 + 2] * k)
                }
                out.setPixels(outRow, 0, w, 0, ty + y, w, 1)
            }
            val shift = finished * padW
            color.copyInto(color, 0, shift * 3)
            color.fill(0f, color.size - shift * 3)
            weight.copyInto(weight, 0, shift)
            weight.fill(0f, weight.size - shift)
        }

        val current = opened!!
        return RestoreResult(
            bitmap = out,
            cols = xs.size,
            rows = ys.size,
            totalMs = (SystemClock.elapsedRealtimeNanos() - start) / 1e6,
            inferenceMs = inferenceNs / 1e6,
            placement = current.session.placement,
            fallbackReason = current.fallbackReason
        )
    }

    /** Some drivers accept the model and only fail (or return NaN) at run time: switch to CPU then. */
    private fun infer(isFirstTile: Boolean) {
        val session = opened!!.session
        val error = try {
            session.run(input, output)
            if (isFirstTile && session.placement.gpuOps > 0 && !output.isFinite()) "GPU trả về giá trị NaN" else null
        } catch (e: RuntimeException) {
            if (session.placement.gpuOps == 0) throw e
            Log.w("TapeRestorer", "GPU inference failed, switching to CPU", e)
            TapeSession.describeGpuError(e)
        } ?: return
        session.close()
        opened = TapeSession.Opened(TapeSession.openCpu(context), error)
        opened!!.session.run(input, output)
    }

    private fun fillInput(src: Bitmap, tx: Int, ty: Int, row: IntArray) {
        val w = src.width
        input.rewind()
        for (y in 0 until TILE) {
            val sy = reflect(ty + y, src.height)
            if (w >= TILE) {
                src.getPixels(row, 0, TILE, tx, sy, TILE, 1)
            } else {
                src.getPixels(row, 0, w, 0, sy, w, 1)
                for (x in w until TILE) row[x] = row[reflect(x, w)]
            }
            for (x in 0 until TILE) {
                val p = row[x]
                input.putFloat(((p shr 16) and 0xFF) / 255f)
                input.putFloat(((p shr 8) and 0xFF) / 255f)
                input.putFloat((p and 0xFF) / 255f)
            }
        }
    }

    fun close() {
        opened?.session?.close()
        opened = null
        openedMode = null
    }

    companion object {
        private const val TILE = TapeSession.TILE
        private const val OVERLAP = 32

        fun tileCount(w: Int, h: Int) = tileStarts(max(w, TILE)).size * tileStarts(max(h, TILE)).size

        private fun tileStarts(size: Int): List<Int> {
            val last = size - TILE
            return (0 until last step (TILE - OVERLAP)).toList() + last
        }

        /** Mirror without repeating the edge pixel (same as OpenCV BORDER_REFLECT_101). */
        private fun reflect(i: Int, size: Int): Int {
            if (size == 1) return 0
            val period = 2 * (size - 1)
            val m = i % period
            return if (m < size) m else period - m
        }

        private fun toByte(v: Float) = (v * 255f + 0.5f).toInt().coerceIn(0, 255)

        private fun blendWindow(): FloatArray {
            val ramp = FloatArray(TILE) { i ->
                val edge = minOf(i, TILE - 1 - i)
                if (edge < OVERLAP) 0.05f + 0.95f * edge / (OVERLAP - 1) else 1f
            }
            return FloatArray(TILE * TILE) { ramp[it / TILE] * ramp[it % TILE] }
        }

        private fun ByteBuffer.isFinite(): Boolean {
            rewind()
            val floats = asFloatBuffer()
            while (floats.hasRemaining()) if (!floats.get().isFinite()) return false
            return true
        }
    }
}
