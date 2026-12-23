package com.tape.restoration.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.SystemClock
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

enum class YoloTask(val title: String, val metric: String, val asset: String) {
    DETECT("Phát hiện đối tượng", "Box", "models/yolov8n_det_fp32.tflite"),
    SEGMENT("Phân vùng đối tượng", "Mask", "models/yolov8n_seg_fp32.tflite")
}

/** Binary mask limited to the pixels [left, left + width) x [top, top + height) of an image. */
class BoxMask(val left: Int, val top: Int, val width: Int, val height: Int, val bits: BooleanArray)

class YoloPrediction(
    val classId: Int,
    val score: Float,
    val box: RectF, // pixels of the source image
    private val coefficients: FloatArray?,
    private val prototypes: MaskPrototypes?
) {
    /** Mask rasterised on an [outW] x [outH] version of the source image, null for detection. */
    fun mask(outW: Int, outH: Int): BoxMask? = prototypes?.decode(coefficients!!, box, outW, outH)
}

class YoloOutput(val predictions: List<YoloPrediction>, val elapsedMs: Double) {
    /** What is worth drawing. mAP uses every prediction, down to [YoloEngine.MIN_SCORE]. */
    val visible get() = predictions.filter { it.score >= YoloEngine.DISPLAY_SCORE }
}

private class Letterbox(srcW: Int, srcH: Int) {
    val scale = min(YoloEngine.SIZE.toFloat() / srcW, YoloEngine.SIZE.toFloat() / srcH)
    val width = (srcW * scale).roundToInt()
    val height = (srcH * scale).roundToInt()
    val padX = (YoloEngine.SIZE - width) / 2
    val padY = (YoloEngine.SIZE - height) / 2
}

/** The 32 mask prototypes (160x160) of one image plus the mapping back to source pixels. */
class MaskPrototypes(
    private val data: FloatArray, // NHWC
    private val height: Int,
    private val width: Int,
    private val srcW: Int,
    private val srcH: Int,
    private val scale: Float,
    private val padX: Int,
    private val padY: Int
) {
    fun decode(coefficients: FloatArray, box: RectF, outW: Int, outH: Int): BoxMask {
        val toSrcX = srcW.toFloat() / outW
        val toSrcY = srcH.toFloat() / outH
        val x0 = floor(box.left / toSrcX).toInt().coerceIn(0, outW - 1)
        val y0 = floor(box.top / toSrcY).toInt().coerceIn(0, outH - 1)
        val x1 = ceil(box.right / toSrcX).toInt().coerceIn(x0 + 1, outW)
        val y1 = ceil(box.bottom / toSrcY).toInt().coerceIn(y0 + 1, outH)

        val n = coefficients.size
        val logits = FloatArray(height * width) { Float.NaN } // filled lazily, only under the box
        fun logit(px: Int, py: Int): Float {
            val i = py * width + px
            if (logits[i].isNaN()) {
                var sum = 0f
                for (k in 0 until n) sum += coefficients[k] * data[i * n + k]
                logits[i] = sum
            }
            return logits[i]
        }

        val stride = YoloEngine.SIZE.toFloat() / width
        val bits = BooleanArray((x1 - x0) * (y1 - y0))
        for (y in y0 until y1) {
            val fy = (((y + 0.5f) * toSrcY * scale + padY) / stride - 0.5f).coerceIn(0f, height - 1f)
            val py = min(fy.toInt(), height - 2)
            val wy = fy - py
            for (x in x0 until x1) {
                val fx = (((x + 0.5f) * toSrcX * scale + padX) / stride - 0.5f).coerceIn(0f, width - 1f)
                val px = min(fx.toInt(), width - 2)
                val wx = fx - px
                val top = logit(px, py) * (1 - wx) + logit(px + 1, py) * wx
                val bottom = logit(px, py + 1) * (1 - wx) + logit(px + 1, py + 1) * wx
                bits[(y - y0) * (x1 - x0) + (x - x0)] = top * (1 - wy) + bottom * wy > 0f
            }
        }
        return BoxMask(x0, y0, x1 - x0, y1 - y0, bits)
    }
}

/**
 * YOLOv8n FP32 at 640x640 on the CPU. Detection and segmentation are two separate models and run
 * independently of each other.
 *
 * Post-processing uses the usual validation settings (score >= 0.001, NMS IoU 0.7, 300 boxes):
 * mAP integrates the whole precision-recall curve, so cutting at a display threshold would bias it.
 */
class YoloEngine(private val context: Context, private val task: YoloTask) : Closeable {

    private var interpreter: Interpreter? = null
    private val input = floatBuffer(SIZE * SIZE * 3)

    fun predict(src: Bitmap): YoloOutput {
        val interp = interpreter ?: Interpreter(
            loadAssetModel(context, task.asset),
            Interpreter.Options().setNumThreads(cpuThreads()).setUseXNNPACK(true)
        ).also { interpreter = it }

        val start = SystemClock.elapsedRealtimeNanos()
        val box = Letterbox(src.width, src.height)
        fillInput(src, box)

        val shapes = List(interp.outputTensorCount) { interp.getOutputTensor(it).shape() }
        val buffers = shapes.map { floatBuffer(it.fold(1, Int::times)) }
        interp.runForMultipleInputsOutputs(arrayOf(input.apply { rewind() }), buffers.withIndex().associate { it.index to it.value })
        val arrays = buffers.map { b -> b.rewind(); FloatArray(b.capacity() / 4).also { b.asFloatBuffer().get(it) } }

        val head = shapes.indexOfFirst { it.size == 3 } // [1, 4 + classes + coefficients, anchors]
        val proto = shapes.indexOfFirst { it.size == 4 } // [1, 160, 160, 32], segmentation only
        val prototypes = if (proto < 0) null else MaskPrototypes(
            arrays[proto], shapes[proto][1], shapes[proto][2], src.width, src.height, box.scale, box.padX, box.padY
        )
        val predictions = decode(arrays[head], shapes[head][2], src.width, src.height, box, prototypes)
        return YoloOutput(predictions, (SystemClock.elapsedRealtimeNanos() - start) / 1e6)
    }

    private fun fillInput(src: Bitmap, box: Letterbox) {
        val canvasBitmap = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
        val target = RectF(
            box.padX.toFloat(), box.padY.toFloat(),
            (box.padX + box.width).toFloat(), (box.padY + box.height).toFloat()
        )
        Canvas(canvasBitmap).apply {
            drawColor(Color.rgb(114, 114, 114))
            drawBitmap(src, null, target, Paint(Paint.FILTER_BITMAP_FLAG))
        }
        val pixels = IntArray(SIZE * SIZE)
        canvasBitmap.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        canvasBitmap.recycle()

        val floats = input.apply { rewind() }.asFloatBuffer()
        for (p in pixels) {
            floats.put(((p shr 16) and 0xFF) / 255f)
            floats.put(((p shr 8) and 0xFF) / 255f)
            floats.put((p and 0xFF) / 255f)
        }
    }

    private class Candidate(val anchor: Int, val classId: Int, val score: Float, val box: RectF)

    private fun decode(
        out: FloatArray, anchors: Int, srcW: Int, srcH: Int, box: Letterbox, prototypes: MaskPrototypes?
    ): List<YoloPrediction> {
        val bestScore = FloatArray(anchors)
        val bestClass = IntArray(anchors)
        for (c in 0 until NUM_CLASSES) {
            val offset = (4 + c) * anchors
            for (i in 0 until anchors) {
                if (out[offset + i] > bestScore[i]) {
                    bestScore[i] = out[offset + i]
                    bestClass[i] = c
                }
            }
        }

        val candidates = ArrayList<Candidate>()
        for (i in 0 until anchors) {
            if (bestScore[i] < MIN_SCORE) continue
            // Exported boxes are centre/size in pixels of the 640x640 letterboxed input.
            val cx = out[i]
            val cy = out[anchors + i]
            val halfW = out[2 * anchors + i] / 2
            val halfH = out[3 * anchors + i] / 2
            val rect = RectF(
                ((cx - halfW - box.padX) / box.scale).coerceIn(0f, srcW.toFloat()),
                ((cy - halfH - box.padY) / box.scale).coerceIn(0f, srcH.toFloat()),
                ((cx + halfW - box.padX) / box.scale).coerceIn(0f, srcW.toFloat()),
                ((cy + halfH - box.padY) / box.scale).coerceIn(0f, srcH.toFloat())
            )
            if (rect.width() > 0f && rect.height() > 0f) candidates += Candidate(i, bestClass[i], bestScore[i], rect)
        }

        val kept = ArrayList<Candidate>()
        for (candidate in candidates.sortedByDescending { it.score }) {
            if (kept.size == MAX_DETECTIONS) break
            if (kept.none { it.classId == candidate.classId && boxIoU(it.box, candidate.box) > NMS_IOU }) kept += candidate
        }
        return kept.map { c ->
            val coefficients = prototypes?.let {
                FloatArray(NUM_COEFFICIENTS) { k -> out[(4 + NUM_CLASSES + k) * anchors + c.anchor] }
            }
            YoloPrediction(c.classId, c.score, c.box, coefficients, prototypes)
        }
    }

    override fun close() {
        interpreter?.close()
        interpreter = null
    }

    companion object {
        const val SIZE = 640
        const val MIN_SCORE = 0.001f
        const val DISPLAY_SCORE = 0.25f
        private const val NMS_IOU = 0.7f
        private const val MAX_DETECTIONS = 300
        private const val NUM_CLASSES = 80
        private const val NUM_COEFFICIENTS = 32

        fun boxIoU(a: RectF, b: RectF): Float {
            val w = max(0f, min(a.right, b.right) - max(a.left, b.left))
            val h = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
            val inter = w * h
            return inter / max(a.width() * a.height() + b.width() * b.height() - inter, 1e-6f)
        }
    }
}
