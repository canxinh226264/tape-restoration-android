package com.tape.restoration.ml

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import com.tape.restoration.data.GtAnnotation

data class MapScore(val map50: Double, val map5095: Double)

/**
 * COCO-style mAP: greedy matching per image and class at IoU 0.50..0.95, then 101-point
 * interpolated AP averaged over the classes that appear in the ground truth.
 */
object MapEvaluator {

    private const val THRESHOLDS = 10

    /** [hits] has bit t set when the prediction is a true positive at IoU 0.50 + 0.05 * t. */
    internal class Match(val score: Float, val hits: Int)

    /** Matching result of one image. Small, so images and masks can be released right after. */
    class ImageResult internal constructor(
        private val matches: Map<Int, List<Match>>,
        private val groundTruths: Map<Int, Int>
    ) {
        internal companion object {
            fun score(results: List<ImageResult>): MapScore {
                val classes = results.flatMap { it.groundTruths.keys }.distinct()
                if (classes.isEmpty()) return MapScore(0.0, 0.0)
                val ap = classes.map { c ->
                    val total = results.sumOf { it.groundTruths[c] ?: 0 }
                    val ranked = results.flatMap { it.matches[c].orEmpty() }.sortedByDescending { it.score }
                    DoubleArray(THRESHOLDS) { t -> averagePrecision(ranked, t, total) }
                }
                return MapScore(ap.map { it[0] }.average(), ap.map { it.average() }.average())
            }
        }
    }

    fun score(results: List<ImageResult>): MapScore = ImageResult.score(results)

    fun evaluate(
        task: YoloTask, predictions: List<YoloPrediction>, annotations: List<GtAnnotation>, width: Int, height: Int
    ): ImageResult {
        val matches = HashMap<Int, List<Match>>()
        val byClass = annotations.groupBy { it.classId }
        // Classes that were predicted but are not in this image count too: they are false positives.
        for (classId in byClass.keys + predictions.map { it.classId }) {
            val truths = byClass[classId].orEmpty()
            val candidates = predictions.filter { it.classId == classId } // already sorted by score
            val iou: List<DoubleArray> = if (truths.isEmpty()) emptyList() else when (task) {
                YoloTask.DETECT -> {
                    val boxes = truths.map { it.box(width, height) }
                    candidates.map { p -> DoubleArray(boxes.size) { YoloEngine.boxIoU(p.box, boxes[it]).toDouble() } }
                }
                YoloTask.SEGMENT -> {
                    val masks = truths.map { rasterize(it.polygonNorm, width, height) }
                    val areas = masks.map { m -> m.count { it } }
                    candidates.map { p ->
                        val mask = p.mask(width, height)!!
                        DoubleArray(masks.size) { maskIoU(mask, masks[it], areas[it], width) }
                    }
                }
            }
            val hits = IntArray(candidates.size)
            for (t in 0 until THRESHOLDS) {
                val threshold = 0.5 + 0.05 * t
                val taken = BooleanArray(truths.size)
                for (i in candidates.indices) {
                    val best = truths.indices.filter { !taken[it] }.maxByOrNull { iou[i][it] } ?: break
                    if (iou[i][best] >= threshold) {
                        taken[best] = true
                        hits[i] = hits[i] or (1 shl t)
                    }
                }
            }
            matches[classId] = candidates.mapIndexed { i, p -> Match(p.score, hits[i]) }
        }
        return ImageResult(matches, byClass.mapValues { it.value.size })
    }

    private fun averagePrecision(ranked: List<Match>, t: Int, total: Int): Double {
        val recall = DoubleArray(ranked.size)
        val precision = DoubleArray(ranked.size)
        var tp = 0
        for ((i, m) in ranked.withIndex()) {
            if ((m.hits shr t) and 1 == 1) tp++
            recall[i] = tp.toDouble() / total
            precision[i] = tp.toDouble() / (i + 1)
        }
        for (i in precision.size - 2 downTo 0) precision[i] = maxOf(precision[i], precision[i + 1])
        var sum = 0.0
        var i = 0
        for (r in 0..100) {
            while (i < recall.size && recall[i] < r / 100.0) i++
            if (i == recall.size) break
            sum += precision[i]
        }
        return sum / 101
    }

    private fun maskIoU(mask: BoxMask, truth: BooleanArray, truthArea: Int, imageWidth: Int): Double {
        var inter = 0
        var area = 0
        for (y in 0 until mask.height) {
            val truthRow = (mask.top + y) * imageWidth + mask.left
            for (x in 0 until mask.width) {
                if (mask.bits[y * mask.width + x]) {
                    area++
                    if (truth[truthRow + x]) inter++
                }
            }
        }
        val union = area + truthArea - inter
        return if (union == 0) 0.0 else inter.toDouble() / union
    }

    private fun GtAnnotation.box(w: Int, h: Int) =
        RectF(bboxNorm[0] * w, bboxNorm[1] * h, bboxNorm[2] * w, bboxNorm[3] * h)

    private fun rasterize(polygon: FloatArray, w: Int, h: Int): BooleanArray {
        val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val path = Path()
        for (i in polygon.indices step 2) {
            val x = polygon[i] * w
            val y = polygon[i + 1] * h
            if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
        }
        path.close()
        Canvas(bitmap).drawPath(path, Paint().apply { color = Color.WHITE })
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)
        bitmap.recycle()
        return BooleanArray(w * h) { pixels[it] ushr 24 > 127 }
    }
}
