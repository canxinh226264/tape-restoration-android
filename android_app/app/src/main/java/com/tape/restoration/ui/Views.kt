package com.tape.restoration.ui

import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TableLayout
import android.widget.TextView
import com.google.android.material.bottomnavigation.BottomNavigationView
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.card.MaterialCardView
import com.google.android.material.chip.ChipGroup
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.tape.restoration.R

/* Typed handles to the views of each layout. */

class MainViews(val root: View) {
    val jobBar: LinearLayout = root.findViewById(R.id.jobBar)
    val jobText: TextView = root.findViewById(R.id.jobText)
    val jobProgress: LinearProgressIndicator = root.findViewById(R.id.jobProgress)
    val cancelButton: Button = root.findViewById(R.id.cancelButton)
    val navigation: BottomNavigationView = root.findViewById(R.id.navigation)
    val restorePage = RestorePage(root.findViewById(R.id.restorePage))
    val evaluatePage = EvaluatePage(root.findViewById(R.id.evaluatePage))
    val benchmarkPage = BenchmarkPage(root.findViewById(R.id.benchmarkPage))
}

class RestorePage(val root: View) {
    val degradationChips: ChipGroup = root.findViewById(R.id.degradationChips)
    val degradationNote: TextView = root.findViewById(R.id.degradationNote)
    val thumbnails: LinearLayout = root.findViewById(R.id.thumbnails)
    val compare: CompareView = root.findViewById(R.id.compare)
    val imageInfo: TextView = root.findViewById(R.id.imageInfo)
    val modeGroup: MaterialButtonToggleGroup = root.findViewById(R.id.modeGroup)
    val modeAuto: Button = root.findViewById(R.id.modeAuto)
    val modeGpu: Button = root.findViewById(R.id.modeGpu)
    val modePartial: Button = root.findViewById(R.id.modePartial)
    val modeCpu: Button = root.findViewById(R.id.modeCpu)
    val restoreButton: Button = root.findViewById(R.id.restoreButton)
    val resultCard: MaterialCardView = root.findViewById(R.id.resultCard)
    val figures: LinearLayout = root.findViewById(R.id.figures)
    val resultDetails: TableLayout = root.findViewById(R.id.resultDetails)
    val saveButton: Button = root.findViewById(R.id.saveButton)
}

class EvaluatePage(val root: View) {
    val batchNote: TextView = root.findViewById(R.id.batchNote)
    val batchDetectButton: Button = root.findViewById(R.id.batchDetectButton)
    val batchDetectResult: LinearLayout = root.findViewById(R.id.batchDetectResult)
    val batchSegmentButton: Button = root.findViewById(R.id.batchSegmentButton)
    val batchSegmentResult: LinearLayout = root.findViewById(R.id.batchSegmentResult)
    val currentImage: TextView = root.findViewById(R.id.currentImage)
    val detectButton: Button = root.findViewById(R.id.detectButton)
    val segmentButton: Button = root.findViewById(R.id.segmentButton)
    val singleResult: LinearLayout = root.findViewById(R.id.singleResult)
    val beforeCaption: TextView = root.findViewById(R.id.beforeCaption)
    val beforeImage: ImageView = root.findViewById(R.id.beforeImage)
    val afterCaption: TextView = root.findViewById(R.id.afterCaption)
    val afterImage: ImageView = root.findViewById(R.id.afterImage)
    val singleTable: LinearLayout = root.findViewById(R.id.singleTable)
}

class BenchmarkPage(val root: View) {
    val deviceInfo: TextView = root.findViewById(R.id.deviceInfo)
    val benchmarkAllButton: Button = root.findViewById(R.id.benchmarkAllButton)
    val verdict: TextView = root.findViewById(R.id.verdict)
    val fullGpuCard = BenchmarkCard(root.findViewById(R.id.fullGpuCard))
    val partialGpuCard = BenchmarkCard(root.findViewById(R.id.partialGpuCard))
    val cpuCard = BenchmarkCard(root.findViewById(R.id.cpuCard))
}

class BenchmarkCard(val root: View) {
    val title: TextView = root.findViewById(R.id.title)
    val runButton: Button = root.findViewById(R.id.runButton)
    val description: TextView = root.findViewById(R.id.description)
    val figure: TextView = root.findViewById(R.id.figure)
    val details: TableLayout = root.findViewById(R.id.details)
    val rawError: TextView = root.findViewById(R.id.rawError)
}
