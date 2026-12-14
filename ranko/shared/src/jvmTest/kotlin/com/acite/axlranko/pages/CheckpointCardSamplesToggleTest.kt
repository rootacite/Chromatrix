package com.acite.axlranko.pages

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.padding
import androidx.compose.ui.ImageComposeScene
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.PointerButton
import androidx.compose.ui.input.pointer.PointerButtons
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import com.acite.axlranko.model.CheckpointItem
import com.acite.axlranko.model.SampleItem
import com.acite.axlranko.pages.components.BlindTestLeaderboardRow
import com.acite.axlranko.pages.components.CheckpointRow
import com.acite.axlranko.pages.components.attachBlindTestLeaderboard
import com.acite.axlranko.pages.components.sortCheckpointRowsByBlindTest
import com.acite.axlranko.ui.theme.RankoTheme
import java.awt.GraphicsEnvironment
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The sample area of a checkpoint card folds away and comes back: the card is composed with 24
 * images and the Hide/Show button is clicked the way a user would, so what is asserted is the
 * screen after the click rather than the state variable behind it. Skipped on a headless JVM.
 */
class CheckpointCardSamplesToggleTest {

    private fun walk(node: SemanticsNode, out: MutableList<SemanticsNode>) {
        out += node
        node.children.forEach { walk(it, out) }
    }

    private fun nodes(scene: ImageComposeScene): List<SemanticsNode> {
        scene.render()
        val found = mutableListOf<SemanticsNode>()
        scene.semanticsOwners.forEach { owner -> walk(owner.rootSemanticsNode, found) }
        return found
    }

    private fun nodeWithText(nodes: List<SemanticsNode>, text: String): SemanticsNode? =
        nodes.firstOrNull { node ->
            node.config.getOrNull(SemanticsProperties.Text).orEmpty().any { it.text == text }
        }

    private fun nodeWithContentDescription(nodes: List<SemanticsNode>, desc: String): SemanticsNode? =
        nodes.firstOrNull { node ->
            node.config.getOrNull(SemanticsProperties.ContentDescription).orEmpty().any { it == desc }
        }

    private fun click(scene: ImageComposeScene, x: Float, y: Float) {
        val down = PointerButtons(isPrimaryPressed = true)
        scene.sendPointerEvent(
            PointerEventType.Press,
            Offset(x, y),
            button = PointerButton.Primary,
            buttons = down,
        )
        scene.sendPointerEvent(
            PointerEventType.Release,
            Offset(x, y),
            button = PointerButton.Primary,
            buttons = PointerButtons(),
        )
        scene.render()
    }

    @Test
    fun theSampleGridFoldsAndUnfolds() {
        if (GraphicsEnvironment.isHeadless()) return
        val checkpoint = CheckpointItem(
            path = "/out/rein_20260911_120000/rein_s3050/rein.safetensors",
            runId = "rein_20260911_120000",
            dir = "rein_s3050",
            filename = "rein.safetensors",
            step = 3050,
            sizeBytes = 24_000_000,
            outputName = "rein",
        )
        val samples = (0 until 24).map { index ->
            SampleItem(
                filename = "rein_003050_p${index % 6}_${index / 6}.png",
                setIndex = index % 6,
                repeatIdx = index / 6,
                path = "/out/rein_20260911_120000/rein_samples/rein_003050_p${index % 6}_${index / 6}.png",
            )
        }
        val scene = ImageComposeScene(width = 900, height = 1500, density = Density(1f)) {
            RankoTheme {
                Column(Modifier.padding(12.dp)) {
                    CheckpointRowCard(
                        row = CheckpointRow(
                            checkpoint = checkpoint,
                            step = 3050,
                            samples = samples,
                            generated = emptyList(),
                            running = null,
                        ),
                        thumbSize = 60f,
                        showSetBadges = false,
                        newJobIds = emptySet(),
                        gpuFree = true,
                        starting = false,
                        busyElsewhere = false,
                        startingEvaluation = false,
                        pinning = false,
                        pinEnabled = true,
                        exportInFlightPath = null,
                        exportResult = null,
                        clearingSamples = false,
                        clearSamplesResult = null,
                        onOpen = {},
                        onGenerate = {},
                        onEvaluate = { _, _, _ -> },
                        onCancelEvaluation = {},
                        onOpenEvaluation = {},
                        onTogglePin = {},
                        onSaveAs = {},
                        onSendToAutomation = {},
                        onClearSamples = {},
                    )
                }
            }
        }
        try {
            val initial = nodes(scene)
            val headerText = nodeWithText(initial, "24 images")
            assertTrue(headerText != null, "the image count is shown")
            assertTrue(nodeWithContentDescription(initial, "Expand samples") != null, "the disclosure icon is present")
            assertTrue(nodeWithText(initial, "+18 Photos") != null, "the +18 Photos indicator is shown when collapsed")

            click(
                scene,
                headerText.positionInRoot.x + headerText.size.width / 2f,
                headerText.positionInRoot.y + headerText.size.height / 2f,
            )

            val unfolded = nodes(scene)
            assertTrue(nodeWithContentDescription(unfolded, "Collapse samples") != null, "icon flips to Collapse samples")
            assertTrue(nodeWithText(unfolded, "+18 Photos") == null, "+18 Photos is gone when unfolded")
            assertTrue(nodeWithText(unfolded, "24 images") != null, "the count stays while unfolded")

            val unfoldedHeader = nodeWithText(unfolded, "24 images")!!
            click(
                scene,
                unfoldedHeader.positionInRoot.x + unfoldedHeader.size.width / 2f,
                unfoldedHeader.positionInRoot.y + unfoldedHeader.size.height / 2f,
            )
            val foldedAgain = nodes(scene)
            assertTrue(nodeWithContentDescription(foldedAgain, "Expand samples") != null, "the icon flips back to Expand samples")
            assertTrue(nodeWithText(foldedAgain, "+18 Photos") != null, "the +18 Photos comes back")
        } finally {
            scene.close()
        }
    }

    @Test
    fun trophyBadgesAndBlindTestStatsAreRendered() {
        if (GraphicsEnvironment.isHeadless()) return
        val checkpoint = CheckpointItem(
            path = "/out/test/s1000.safetensors",
            dir = "s1000",
            step = 1000,
        )
        val blindTestRow = BlindTestLeaderboardRow(
            rank = 1,
            checkpointPath = checkpoint.path,
            step = 1000,
            rating = 1580.0,
            uncertainty = 30.0,
            conservativeScore = 1550.0,
            wins = 8,
            losses = 2,
            matches = 10,
            winRate = 0.8,
        )
        val scene = ImageComposeScene(width = 900, height = 600, density = Density(1f)) {
            RankoTheme {
                Column(Modifier.padding(12.dp)) {
                    CheckpointRowCard(
                        row = CheckpointRow(
                            checkpoint = checkpoint,
                            step = 1000,
                            samples = emptyList(),
                            generated = emptyList(),
                            running = null,
                            blindTest = blindTestRow,
                        ),
                        thumbSize = 60f,
                        showSetBadges = false,
                        newJobIds = emptySet(),
                        gpuFree = true,
                        starting = false,
                        busyElsewhere = false,
                        startingEvaluation = false,
                        pinning = false,
                        pinEnabled = true,
                        exportInFlightPath = null,
                        exportResult = null,
                        clearingSamples = false,
                        clearSamplesResult = null,
                        onOpen = {},
                        onGenerate = {},
                        onEvaluate = { _, _, _ -> },
                        onCancelEvaluation = {},
                        onOpenEvaluation = {},
                        onTogglePin = {},
                        onSaveAs = {},
                        onSendToAutomation = {},
                        onClearSamples = {},
                    )
                }
            }
        }
        try {
            val allNodes = nodes(scene)
            assertTrue(nodeWithText(allNodes, "🏆 #1 · 1580 Elo") != null, "Trophy #1 badge is rendered in header")
            assertTrue(allNodes.any { node ->
                node.config.getOrNull(SemanticsProperties.Text).orEmpty().any { it.text.contains("Blind Test: 80% Win") }
            }, "Blind test win rate is in subtitle")
        } finally {
            scene.close()
        }
    }

    @Test
    fun sortCheckpointsByBlindTestRatingOrdersCorrectly() {
        val cp1 = CheckpointItem(path = "/cp1", step = 1000)
        val cp2 = CheckpointItem(path = "/cp2", step = 2000)
        val cp3 = CheckpointItem(path = "/cp3", step = 3000)
        val cpUnrated = CheckpointItem(path = "/cpUnrated", step = 4000)

        val rows = listOf(
            CheckpointRow(checkpoint = cp1, step = 1000, samples = emptyList(), generated = emptyList(), running = null),
            CheckpointRow(checkpoint = cp2, step = 2000, samples = emptyList(), generated = emptyList(), running = null),
            CheckpointRow(checkpoint = cp3, step = 3000, samples = emptyList(), generated = emptyList(), running = null),
            CheckpointRow(checkpoint = cpUnrated, step = 4000, samples = emptyList(), generated = emptyList(), running = null),
        )

        val leaderboard = listOf(
            BlindTestLeaderboardRow(rank = 1, checkpointPath = "/cp2", step = 2000, rating = 1600.0, uncertainty = 20.0, conservativeScore = 1580.0, wins = 9, losses = 1, matches = 10, winRate = 0.9),
            BlindTestLeaderboardRow(rank = 2, checkpointPath = "/cp1", step = 1000, rating = 1520.0, uncertainty = 25.0, conservativeScore = 1495.0, wins = 6, losses = 4, matches = 10, winRate = 0.6),
            BlindTestLeaderboardRow(rank = 3, checkpointPath = "/cp3", step = 3000, rating = 1450.0, uncertainty = 30.0, conservativeScore = 1420.0, wins = 3, losses = 7, matches = 10, winRate = 0.3),
        )

        val attached = attachBlindTestLeaderboard(rows, leaderboard)
        val sorted = sortCheckpointRowsByBlindTest(attached)

        assertEquals("/cp2", sorted[0].checkpoint?.path, "1st should be cp2 with highest rating")
        assertEquals(1, sorted[0].blindTest?.rank)
        assertEquals("/cp1", sorted[1].checkpoint?.path, "2nd should be cp1")
        assertEquals(2, sorted[1].blindTest?.rank)
        assertEquals("/cp3", sorted[2].checkpoint?.path, "3rd should be cp3")
        assertEquals(3, sorted[2].blindTest?.rank)
        assertEquals("/cpUnrated", sorted[3].checkpoint?.path, "Unrated should follow after all evaluated ones")
    }
}
