package com.tape.restoration.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import org.json.JSONObject

data class GtAnnotation(
    val classId: Int,
    val className: String,
    val bboxNorm: FloatArray,    // [x1, y1, x2, y2] in [0, 1]
    val polygonNorm: FloatArray  // [x1, y1, x2, y2, ...] in [0, 1]
)

data class TestImageItem(
    val id: String,
    val degradationType: String,
    val degradedRelPath: String,
    val cleanRelPath: String,
    val width: Int,
    val height: Int,
    val annotations: List<GtAnnotation>
)

class TestDatasetRepository(private val context: Context) {

    val degradationTypes: List<String>
    val degradationNames: Map<String, String>
    val degradationDescriptions: Map<String, String>
    val cocoClasses: List<String>
    val items: List<TestImageItem>

    init {
        val jsonText = context.assets.open("test_images/manifest.json")
            .bufferedReader(Charsets.UTF_8)
            .use { it.readText() }
        val root = JSONObject(jsonText)

        val degTypesArr = root.getJSONArray("degradation_types")
        degradationTypes = List(degTypesArr.length()) { degTypesArr.getString(it) }

        val names = root.getJSONObject("degradation_display_names")
        degradationNames = degradationTypes.associateWith { names.getString(it) }
        val descriptions = root.getJSONObject("degradation_descriptions")
        degradationDescriptions = degradationTypes.associateWith { descriptions.getString(it) }

        val clsArr = root.getJSONArray("coco_classes")
        cocoClasses = List(clsArr.length()) { clsArr.getString(it) }

        val itemsArr = root.getJSONArray("items")
        items = List(itemsArr.length()) { idx ->
            val obj = itemsArr.getJSONObject(idx)
            val annsArr = obj.getJSONArray("annotations")
            val anns = List(annsArr.length()) { aIdx ->
                val aObj = annsArr.getJSONObject(aIdx)
                val bArr = aObj.getJSONArray("bbox")
                val pArr = aObj.getJSONArray("polygon")
                GtAnnotation(
                    classId = aObj.getInt("class_id"),
                    className = aObj.getString("class_name"),
                    bboxNorm = FloatArray(4) { bArr.getDouble(it).toFloat() },
                    polygonNorm = FloatArray(pArr.length()) { pArr.getDouble(it).toFloat() }
                )
            }
            TestImageItem(
                id = obj.getString("id"),
                degradationType = obj.getString("degradation_type"),
                degradedRelPath = obj.getString("degraded_rel_path"),
                cleanRelPath = obj.getString("clean_rel_path"),
                width = obj.getInt("width"),
                height = obj.getInt("height"),
                annotations = anns
            )
        }
    }

    fun getItemsByDegradation(degradationType: String): List<TestImageItem> {
        return items.filter { it.degradationType == degradationType }
    }

    fun loadDegradedBitmap(item: TestImageItem): Bitmap {
        return loadAssetBitmap("test_images/${item.degradedRelPath}")
    }

    fun loadCleanBitmap(item: TestImageItem): Bitmap {
        return loadAssetBitmap("test_images/${item.cleanRelPath}")
    }

    fun loadThumbnail(item: TestImageItem): Bitmap =
        loadAssetBitmap("test_images/${item.degradedRelPath}", sampleSize = 2)

    private fun loadAssetBitmap(assetPath: String, sampleSize: Int = 1): Bitmap {
        val opts = BitmapFactory.Options().apply {
            inScaled = false
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return context.assets.open(assetPath).use { stream ->
            BitmapFactory.decodeStream(stream, null, opts)
                ?: throw IllegalStateException("Cannot decode bitmap: $assetPath")
        }
    }
}
