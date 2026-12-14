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
import com.acite.axlranko.pages.components.automation.PromptEditorActions
import com.acite.axlranko.pages.components.automation.PromptPageEditor
import com.acite.axlranko.prompt.PromptLang
import com.acite.axlranko.prompt.PromptMode
import com.acite.axlranko.prompt.WizardModel
import com.acite.axlranko.prompt.defaultSpec
import com.acite.axlranko.prompt.parseMatrix
import com.acite.axlranko.ui.theme.RankoTheme
import java.awt.GraphicsEnvironment
import java.awt.Toolkit
import java.awt.datatransfer.DataFlavor
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class PromptCopyButtonTest {

    private val matrix by lazy {
        parseMatrix(File(repoRoot(), "input_matrix.txt").readText(Charsets.UTF_8))
    }

    private fun repoRoot(): File {
        var dir: File? = File(System.getProperty("user.dir").orEmpty()).absoluteFile
        while (dir != null) {
            if (File(dir, "input_matrix.txt").isFile && File(dir, "trainer").isDirectory) return dir
            dir = dir.parentFile
        }
        throw AssertionError("could not find the repo root")
    }

    private fun testActions(
        onToggleClothing: (List<String>) -> Unit = {},
        onSetFigure: (List<String>) -> Unit = {},
    ) = PromptEditorActions(
        setCharacter = {}, setQualitySuffix = {}, setMode = {}, setExposure = { _, _ -> },
        setClothingAny = {}, toggleClothing = onToggleClothing, setChest = {}, setBelly = {},
        setFigure = onSetFigure, setPussyShape = {}, setPussyHair = {}, setFaceGroup = { _, _ -> },
        toggleFaceTag = { _, _ -> }, setSceneAny = {}, toggleScene = {}, setSceneGroup = { _, _ -> },
        setFamilyAny = {}, toggleFamily = {}, setVaginalRatio = {}, setStageWeight = { _, _ -> },
        setInvisiblePenis = {}, setPoseAny = {}, togglePose = {}, setCount = {}, setSeedText = {},
    )

    private fun scene(pageKey: String, actions: PromptEditorActions): ImageComposeScene {
        val spec = defaultSpec().also { it.mode = PromptMode.Sfw }
        return ImageComposeScene(width = 600, height = 1200, density = Density(1f)) {
            RankoTheme {
                Column(Modifier.padding(14.dp)) {
                    PromptPageEditor(
                        pageKey = pageKey,
                        spec = spec,
                        matrix = matrix,
                        lang = PromptLang.English,
                        seedText = "",
                        actions = actions,
                    )
                }
            }
        }
    }

    private fun nodes(scene: ImageComposeScene): List<SemanticsNode> {
        scene.render()
        val found = mutableListOf<SemanticsNode>()
        fun walk(node: SemanticsNode) {
            found += node
            node.children.forEach { walk(it) }
        }
        scene.semanticsOwners.forEach { walk(it.rootSemanticsNode) }
        return found
    }

    private fun click(scene: ImageComposeScene, node: SemanticsNode) {
        val x = node.positionInRoot.x + node.size.width / 2f
        val y = node.positionInRoot.y + node.size.height / 2f
        val down = PointerButtons(isPrimaryPressed = true)
        scene.sendPointerEvent(PointerEventType.Press, Offset(x, y), button = PointerButton.Primary, buttons = down)
        scene.sendPointerEvent(PointerEventType.Release, Offset(x, y), button = PointerButton.Primary, buttons = PointerButtons())
        scene.render()
    }

    @Test
    fun clothingRowsHaveCopyButtonsThatCopyPrompt() {
        if (GraphicsEnvironment.isHeadless()) return
        val toggled = mutableListOf<List<String>>()
        val actions = testActions(onToggleClothing = { toggled += it })
        val scene = scene("clothing", actions)
        try {
            val allNodes = nodes(scene)
            val copyButtons = allNodes.filter {
                it.config.getOrNull(SemanticsProperties.ContentDescription)?.contains("Copy prompt") == true
            }
            assertTrue(copyButtons.isNotEmpty(), "Clothing page should have copy buttons")

            val expectedEntry = WizardModel.allowedClothing(matrix, defaultSpec().exposure).first()
            val expectedBlob = expectedEntry.blob

            // Click the first copy button
            click(scene, copyButtons.first())

            // Clipboard should now contain expectedBlob
            val clipboardText = Toolkit.getDefaultToolkit().systemClipboard.getData(DataFlavor.stringFlavor) as String
            assertEquals(expectedBlob, clipboardText)

            // Clicking copy button should not have toggled the row selection
            assertTrue(toggled.isEmpty(), "Clicking copy button must not toggle row selection")
        } finally {
            scene.close()
        }
    }

    @Test
    fun figureRowsHaveCopyButtonsThatCopyPrompt() {
        if (GraphicsEnvironment.isHeadless()) return
        val selected = mutableListOf<List<String>>()
        val actions = testActions(onSetFigure = { selected += it })
        val scene = scene("figure", actions)
        try {
            val allNodes = nodes(scene)
            val copyButtons = allNodes.filter {
                it.config.getOrNull(SemanticsProperties.ContentDescription)?.contains("Copy prompt") == true
            }
            assertTrue(copyButtons.isNotEmpty(), "Figure page should have copy buttons")

            val expectedEntry = matrix.figure.first()
            val expectedBlob = expectedEntry.blob

            click(scene, copyButtons.first())

            val clipboardText = Toolkit.getDefaultToolkit().systemClipboard.getData(DataFlavor.stringFlavor) as String
            assertEquals(expectedBlob, clipboardText)
            assertTrue(selected.isEmpty(), "Clicking copy button must not select figure row")
        } finally {
            scene.close()
        }
    }
}
