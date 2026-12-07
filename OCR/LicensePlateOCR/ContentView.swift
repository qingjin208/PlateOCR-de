/*
 License Plate OCR SDK — Demo App

 Abstract:
 Device split at RUNTIME, detected by the public hinge API (iOS 27.1+):
 `onHingeChange { _, context in ... }` reports `context.hinge != nil` on iPhone Duo
 (folded, tented or unfolded — any pose) and `nil` on every straight iPhone. That one
 signal drives two DIFFERENT UI designs; it works on Duo hardware and the Duo Simulator
 alike, and needs no hard-coded model identifier.

 • iPhone Duo (hinge present) — three layouts:
     - folded (compact / outer display): a right-side vertical control rail sits directly
       below the status bar, holding the Camera / Photos / Video switcher and the three
       recognition buttons (Start / Pause / End). Preview + results fill the remaining width.
     - expanded landscape: the title and recognition picture are on the left screen, the
       result list on the right screen; no full-width top bar.
     - expanded portrait: top function bar plus two panes (picture left, results right).
   All mode / recognition controls are standard ToolbarItems so the system places them in
   the vertical bar on the outer display and in the top bar in portrait.

 • Straight iPhone — e.g. iPhone 12 (hinge nil, incl. iOS < 27.1) — the PRE-Duo layout,
   unchanged by the Duo work: a single scrolling column with a header (region dropdown
   + full-width source segment), the recognition preview with a CameraControls row below
   it, then the result cards. No size-class / geometry switch and no Duo toolbar on this path.

 Advanced controls (input channel, enhancement, detector thresholds) live in a bottom
 sheet that is no longer exposed by a header button.

 IMPORTANT — detection/overlay alignment:
 The image overlay (`PlateQuadOverlay`) still maps normalized detection boxes onto the
 displayed picture with a `GeometryReader` scaled-to-fit transform, so boxes stay glued
 to the plate. The camera/video overlays live in `CameraPreview`/`VideoPlatePreview`
 and keep their own aspect-fill / `videoRect` mapping. This redesign only changes chrome
 and cards; it does NOT touch those geometry mappings.
 */

import SwiftUI
import PhotosUI
import CoreTransferable
import CoreGraphics
import CoreImage
import ImageIO
import UniformTypeIdentifiers
import UIKit
import AVFoundation
import PDFKit

/// Accent colour matching the HTML mockup (#2f6bff). Internal so CameraView can reuse it.
let appAccent = Color(red: 0.184, green: 0.420, blue: 1.0)

enum MediaSource: String, CaseIterable, Hashable {
    case camera = "Camera"
    case image = "Photos"
    case video = "Video"
}

struct ContentView: View {
    // Share the bundled plate detector and PaddleOCR across all media sources.
    @State private var recognizer: LicensePlateRecognizer
    /// US-plate SDK adapter. Both engines conform to `LicensePlateRecognizing`, so the
    /// camera controller can be swapped without touching its capture pipeline.
    @State private var usRecognizer: USPlateRecognitionService
    /// Header menu selection. German remains the default so existing behaviour is unchanged.
    @State private var plateRegion: PlateRegion = .germany
    @State private var source: MediaSource = .camera
    @State private var cameraController: CameraController
    /// Opt-in SDK strengthening. One master switch in the sheet plus three isolated
    /// sub-switches, so a regression can be narrowed down on device.
    @State private var enhancements: RecognitionEnhancements

    /// One recognizer is shared by the image/video pipeline and the live camera
    /// so the YOLO model is loaded only once.
    init() {
        // The Demo starts with the enhancements on; the toggle below can turn them off.
        let enhancements = RecognitionEnhancements.on
        let rec: LicensePlateRecognizer
        #if canImport(onnxruntime) || canImport(onnxruntime_mobile_objc) || canImport(onnxruntime_objc)
        // ONNX Runtime linked: use the trained German-plate pose model + PaddleOCR.
        rec = LicensePlateRecognizer(poseModelName: "De-plate-pose",
                                     enhancements: enhancements)
        #else
        // No ONNX runtime linked: the SDK has exactly one detector (the LibreYOLO ONNX
        // pose model) and one OCR engine (PaddleOCR), both requiring ORT. Without the
        // pod there is NO detector at all. Build around the unavailable-stubs so the
        // app still runs and the triage line explains why nothing works instead of
        // crashing. `PaddleOCR.makeRecognizer()` returns the fail-loud stub here.
        rec = LicensePlateRecognizer(detector: LicensePlateDetectorUnavailable(error:
                LicensePlateError.invalidInput(
                    "onnxruntime not linked: run pod install first, then build with LicensePlateOCR.xcworkspace.")),
                                     recognizer: PaddleOCR.makeRecognizer())
        rec.enhancements = enhancements
        #endif
        _recognizer = State(initialValue: rec)
        _usRecognizer = State(initialValue: USPlateRecognitionService())
        _enhancements = State(initialValue: enhancements)
        _cameraController = State(initialValue: CameraController(recognizer: rec))
        // Start with live detection OFF so the camera tab shows the idle guide frame
        // (matching the mockup: tap 开始实时识别 to begin).
        cameraController.liveEnabled = false
    }

    @State private var imageItem: PhotosPickerItem?
    @State private var videoItem: PhotosPickerItem?
    @State private var imageData: Data?
    @State private var displayImage: UIImage?
    @State private var videoURL: URL?

    @State private var mode: RecognitionMode = .accurate   // default = accurate
    /// Letterbox buffer orientation for the detector (top-row-first = PC layout). Debug
    /// switch: with the wrong value the boxes land vertically mirrored and OCR reads nothing.
    @State private var flipLetterbox: Bool = true
    /// Detection confidence gate. The PC reference's Ultralytics default is 0.25
    /// (`截取车牌区域并保存-2.py` calls `model(image)` with no overrides); the app
    /// ships 0.35 to be stricter against false positives.
    @State private var confidenceThreshold: Double = 0.35
    /// NMS IoU. 0.7 mirrors the PC reference. Lower values merge neighbouring plates into
    /// one — the "2-3 plates in frame, only 1 reported" case.
    @State private var nmsIoU: Double = 0.7
    /// Frames sampled from a video (the PC script processes every frame).
    @State private var videoSampleLimit: Double = 50
    /// Reveals the raw model input and the raw detections, so one screenshot settles
    /// whether a bad pass is a wrong tensor or a wrong decode.
    @State private var showDiagnostics: Bool = false
    @State private var rawDetections: [PlateDetection] = []
    @State private var debugSnapshotImage: UIImage?
    @State private var results: [PlateResult] = []
    /// Number of raw detections last pass (before OCR/validation). Shown in the
    /// "nothing recognized" state to distinguish "model saw nothing" from
    /// "model saw plates but OCR/validation rejected them".
    @State private var lastDetectionCount: Int = 0
    @State private var isBusy = false
    @State private var videoProgress = 0.0
    @State private var errorMessage: String?
    /// Plays the selected video so the upload has a visible reaction (the SDK samples
    /// frames for recognition; the player just previews the source clip).
    @State private var player: AVPlayer?
    /// Per-sampled-frame results, used to paint the plate tint while the video plays.
    @State private var videoSamples: [PlateVideoSample] = []
    /// Playback state for the custom video preview (AVPlayerLayer + overlay has no
    /// built-in transport controls).
    @State private var isPlaying = false

    /// Bottom-sheet for advanced controls (input channel / enhancement / thresholds).
    @State private var showSettings = false

    /// The media pass currently running (image or video). A second selection cancels it:
    /// without a token, two passes ran concurrently and whichever finished *last* wrote
    /// `results`, so picking a new photo while an old one was still being recognized could
    /// end up showing the discarded photo's plates.
    @State private var loadTask: Task<Void, Never>?

    /// Drives the camera session lifecycle from the app's foreground/background state so
    /// it is no longer tied to the `CameraView`'s mount/unmount (which caused the black
    /// flash when switching media sources).
    @Environment(\.scenePhase) private var scenePhase
    /// Apple's recommended signal for iPhone Duo: the inner (unfolded) display is
    /// regular/regular, the outer display is compact/regular. Size classes also cover
    /// iPad and Split View, unlike a hard-coded device width or interface orientation.
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass

    /// RUNTIME device identity. Apple's public hinge API (iOS 27.1+) reports a non-nil
    /// `DeviceHinge` on iPhone Duo in every pose and nil on every straight iPhone.
    /// Default false = straight iPhone layout; Duo flips it true via `onHingeChange`.
    /// Unlike `#if targetEnvironment(simulator)` this is correct on Duo HARDWARE too.
    @State private var isDuoDevice = false

    /// First-launch gate: the user-agreement sheet shows until accepted. The flag
    /// persists in UserDefaults (`@AppStorage`), so it appears once per install.
    @AppStorage("hasAcceptedUserAgreement") private var hasAcceptedUserAgreement = false
    @State private var showUserAgreement = false

    // The body is split into small, explicitly typed pieces: the full modifier chain used
    // to blow past the compiler's type-check budget ("unable to type-check this expression
    // in reasonable time"). Each concern now lives in its own property / method below.
    // NOTE: the state reactions are grouped across three computed properties — a single
    // consolidated `.onChange` chain grows with every new setting and WILL hit the budget
    // again (that is exactly the error this file already fixed once). Keep groups ≤ ~6.
    var body: some View {
        sessionReactions
            .task { await initialSetup() }
            // RUNTIME hinge detection: nil on straight iPhone, non-nil on Duo (any pose).
            // The modifier is a no-op below iOS 27.1, where no Duo exists, so the flag
            // stays false and those devices get the pre-Duo layout.
            .modifier(HingeDetector(isDuo: $isDuoDevice))
            // Only Duo carries the system toolbar (vertical bar on the outer display).
            // Straight iPhones use the pre-Duo header + CameraControls instead.
            .toolbar { if self.isDuoDevice { self.duoToolbar } }
            // First-launch user agreement — slides up from the bottom on EVERY
            // layout path (Duo and straight iPhone); the user must accept it
            // before the main UI becomes usable. See UserAgreementView.swift.
            .sheet(isPresented: $showUserAgreement) {
                UserAgreementView(onAccept: {
                    self.hasAcceptedUserAgreement = true
                    self.showUserAgreement = false
                })
            }
    }

    /// Reads the device hinge at runtime and reports whether this is a Duo. Apple's
    /// `onHingeChange` fires immediately with the current context, then on every pose
    /// change; `context.hinge` is nil on straight iPhones. Guarded with `@available`
    /// so the app still builds/runs on iOS 18–27.0, which get the pre-Duo layout.
    private struct HingeDetector: ViewModifier {
        @Binding var isDuo: Bool
        @ViewBuilder
        func body(content: Content) -> some View {
            if #available(iOS 27.1, *) {
                content.onHingeChange { _, context in
                    isDuo = (context.hinge != nil)
                }
            } else {
                content
            }
        }
    }

    /// Standard toolbar content. Every item carries an icon so the system moves it to the
    /// vertical axis on iPhone Duo; the title is used in the overflow menu and in the
    /// horizontal bar.
    ///
    /// The mode switcher uses `.topBarLeading` and the recognition controls use
    /// `.topBarTrailing`. On the Duo vertical bar the system keeps each placement's
    /// original group and inserts a vertical separator between the top and bottom
    /// groups (Apple, "Raise the Bar with iPhone Duo"), so the single capsule reads
    /// as two distinct segments without any hand-drawn background.
    @ToolbarContentBuilder
    private var duoToolbar: some ToolbarContent {
        // Camera / Photos / Video — mode switcher, TOP group (fill = selected).
        ToolbarItem(placement: .topBarLeading) {
            Button { self.source = .camera } label: {
                Label("Camera", systemImage: self.source == .camera ? "camera.fill" : "camera")
            }
        }
        ToolbarItem(placement: .topBarLeading) {
            Button { self.source = .image } label: {
                Label("Photos", systemImage: self.source == .image ? "photo.fill" : "photo")
            }
        }
        ToolbarItem(placement: .topBarLeading) {
            Button { self.source = .video } label: {
                Label("Video", systemImage: self.source == .video ? "video.fill" : "video")
            }
        }
        // Start / Pause (Resume) / Stop — recognition controls, BOTTOM group.
        // `play.fill` for Start keeps it visually distinct from the Camera mode icon.
        ToolbarItem(placement: .topBarTrailing) {
            Button {
                self.cameraController.liveEnabled = true
                self.cameraController.paused = false
            } label: {
                Label("Start", systemImage: "play.fill")
            }
            .disabled(self.source != .camera || self.cameraController.liveEnabled)
        }
        ToolbarItem(placement: .topBarTrailing) {
            Button { self.cameraController.paused.toggle() } label: {
                Label(self.cameraController.paused ? "Resume" : "Pause",
                      systemImage: self.cameraController.paused ? "play.fill" : "pause.fill")
            }
            .disabled(self.source != .camera || !self.cameraController.liveEnabled)
        }
        ToolbarItem(placement: .topBarTrailing) {
            Button { self.cameraController.liveEnabled = false } label: {
                Label("Stop", systemImage: "stop.fill")
            }
            .disabled(self.source != .camera || !self.cameraController.liveEnabled)
        }
        if !self.cameraController.recognitionHistory.isEmpty {
            ToolbarItem(placement: .topBarTrailing) {
                Button { self.cameraController.clearRecognitionHistory() } label: {
                    Label("Clear History", systemImage: "trash")
                }
            }
        }
    }

    /// Top-level chrome with three layouts (see `DuoLayout`): folded is ONE column on
    /// the whole screen (status area → switcher → Start/Pause/Stop → title → picture →
    /// results), expanded landscape puts title+picture left / controls+results right,
    /// and expanded portrait keeps the previous top-bar + two-pane layout. All panes
    /// live in the SAME window and re-evaluate when the device folds / rotates. Primary
    /// signal is the horizontal size class (Apple's iPhone Duo guidance); window
    /// geometry is only a fallback. Explicit `self.` inside the escaping GeometryReader
    /// builder keeps the capture semantics unambiguous under Swift 6 / Xcode 27.
    @ViewBuilder
    private var decoratedContent: some View {
        if isDuoDevice {
            // Duo (hinge detected at runtime): the three current layouts, driven by
            // size class / geometry. Read the trait outside the escaping builder so
            // the closure captures a plain Bool.
            let wideTraits = horizontalSizeClass == .regular
            GeometryReader { geo in
                let layout = Self.resolveLayout(size: geo.size, wide: wideTraits)
                self.rootLayout(layout, size: geo.size)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                    .overlay { self.settingsOverlay }
            }
            .animation(.easeInOut(duration: 0.3), value: showSettings)
        } else {
            // Straight iPhone: the PRE-Duo single scrolling column — region/source
            // header, preview with CameraControls below it, then results. Identical
            // to the build before the Duo work; no size-class switch, no Duo toolbar.
            scrollContent
                .overlay { self.settingsOverlay }
                .animation(.easeInOut(duration: 0.3), value: showSettings)
        }
    }

    /// PRE-Duo iPhone layout, restored verbatim for real devices. Kept as a separate
    /// property so Duo changes in `rootLayout`/`foldedContent` cannot leak into it.
    private var scrollContent: some View {
        ScrollView {
            VStack(spacing: 16) {
                self.header
                self.mediaPreview(cameraHeight: 470)
                self.resultsSection
                self.diagnosticsPanel
                self.errorText
            }
            .padding(.vertical)
        }
    }

    /// PRE-Duo header: region dropdown + full-width Camera / Photos / Video segment.
    private var header: some View {
        VStack(spacing: 10) {
            HStack {
                self.regionMenu()
                Spacer(minLength: 0)
                // Settings gear intentionally hidden — the sheet stays reachable via
                // the on-device advanced controls, exactly as before the Duo work.
            }
            SourceSegment(selection: $source)
                .frame(maxWidth: .infinity)
        }
        .padding(.horizontal)
        .padding(.top, 8)
    }

    /// The three Duo-aware layouts. Folded = compact/outer display, ONE column on the
    /// whole screen; expanded landscape = title + picture left, controls + results right;
    /// expanded portrait = the previous two-pane layout with the full-width top bar.
    private enum DuoLayout: Equatable {
        case foldedRail, expandedLandscape, expandedPortrait
    }

    private static func resolveLayout(size: CGSize, wide: Bool) -> DuoLayout {
        guard wide || isDuoExpanded(size) else { return .foldedRail }
        return size.width >= size.height ? .expandedLandscape : .expandedPortrait
    }

    /// Folded = ONE scrolling column (title + picture + results); the source switcher
    /// and recognition buttons are supplied by the system toolbar, not drawn here.
    /// Expanded layouts keep the two-pane HStack. `CameraView` carries a stable `.id`
    /// so folding / rotating never rebuilds AVCaptureVideoPreviewLayer (black-flash bug).
    @ViewBuilder
    private func rootLayout(_ layout: DuoLayout, size: CGSize) -> some View {
        if layout == .foldedRail {
            self.foldedContent(size: size)
        } else {
            VStack(spacing: 0) {
                if layout == .expandedPortrait { self.duoTopBar }
                HStack(spacing: 0) {
                    self.mediaPane(layout, size: size)
                    self.resultsPane
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            }
        }
    }

    /// Folded Duo: a SINGLE scrolling column — title, recognition picture, results.
    /// The Camera/Photos/Video switcher and Start/Pause/Stop are NOT drawn here: they
    /// are ToolbarItems, so the system places them in the vertical bar under the status
    /// area and reserves the matching safe-area inset for this content automatically.
    private func foldedContent(size: CGSize) -> some View {
        ScrollView {
            VStack(spacing: 16) {
                self.regionMenu(titleFont: .title3.bold())
                    .frame(maxWidth: .infinity, alignment: .leading)
                    // Title was flush with the screen edge: mediaPreview adds its own
                    // horizontal padding, but the title sits directly in this VStack.
                    .padding(.horizontal)

                self.mediaPreview(cameraHeight: self.cameraHeight(for: .foldedRail, size: size))

                self.resultsSection
                self.diagnosticsPanel
                self.errorText
            }
            .padding(.vertical)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    /// Left-hand pane of the two expanded layouts (folded uses `foldedContent`).
    /// Always shows the title + recognition picture; the source switcher and
    /// Start/Pause/Stop come from the system toolbar in every layout (so the preview
    /// never draws a second copy of the transport controls).
    @ViewBuilder
    private func mediaPane(_ layout: DuoLayout, size: CGSize) -> some View {
        VStack(spacing: 0) {
            if layout == .expandedLandscape {
                self.regionMenu(titleFont: .title3.bold())
                    .padding(.horizontal)
                    .padding(.top, 8)
                    .padding(.bottom, 4)
            }
            self.mediaPreview(cameraHeight: self.cameraHeight(for: layout, size: size))
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .padding(12)
    }

    /// Landscape windows are short: derive the preview height from the available
    /// height (minus header + transport row) instead of the old 470pt floor, which
    /// overflowed the screen when unfolded landscape.
    private func cameraHeight(for layout: DuoLayout, size: CGSize) -> CGFloat {
        switch layout {
        // Folded landscape (outer display rotated) leaves far less vertical room;
        // keep the preview inside the window instead of the portrait 470pt floor.
        case .foldedRail: return size.width > size.height ? max(200, size.height - 96) : 470
        case .expandedPortrait: return max(470, size.height * 0.58)
        // Expanded landscape left pane holds only the title + picture now; the
        // switcher and transport row no longer consume vertical space there.
        case .expandedLandscape: return max(220, size.height - 100)
        }
    }

    /// Right-hand results pane for the expanded portrait layout.
    private var resultsPane: some View {
        ScrollView {
            VStack(spacing: 16) {
                self.resultsSection
                self.diagnosticsPanel
                self.errorText
            }
            .padding(.vertical)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .background(Color(.secondarySystemBackground).opacity(0.35))
        .clipShape(RoundedRectangle(cornerRadius: 16))
        .padding(12)
    }

    /// Geometry fallback for the expanded layout. Apple's published inner-display
    /// spec is 1878x2670 px @430 ppi, i.e. roughly 630-670 pt wide depending on the
    /// render scale — below the old 680 pt threshold, which silently left the
    /// unfolded portrait layout in a single column. 640 catches it with margin.
    /// Size classes are the primary signal; this covers apps built against an older
    /// SDK that get letterboxed on the inner display, plus resizable windows whose
    /// trait collection lags the resize. The height + aspect guards keep a landscape
    /// phone (wide but short, e.g. 932x430) out of this fallback — but note the
    /// horizontal-size-class signal still expands a regular-width landscape window
    /// (see `resolveLayout`), which is the desired Duo unfolded-landscape behaviour.
    private static func isDuoExpanded(_ size: CGSize) -> Bool {
        let w = size.width, h = size.height
        guard w >= 640, h >= 600, h > 0 else { return false }
        return w / h <= 1.8
    }

    /// Tunable→SDK sync reactions (every slider/toggle that writes straight into the
    /// recognizer without further handling logic).
    private var tuningReactions: some View {
        decoratedContent
            .onChange(of: flipLetterbox) { _, newValue in handleFlipLetterboxChange(newValue) }
            .onChange(of: confidenceThreshold) { _, v in recognizer.confidenceThreshold = Float(v) }
            .onChange(of: nmsIoU) { _, v in recognizer.nmsIoUThreshold = Float(v) }
            .onChange(of: showDiagnostics) { _, v in recognizer.captureDebugSnapshot = v }
            .onChange(of: enhancements) { _, newValue in handleEnhancementsChange(newValue) }
            .onChange(of: plateRegion) { _, newRegion in handlePlateRegionChange(newRegion) }
    }

    /// Media-source and app-session reactions.
    private var sessionReactions: some View {
        tuningReactions
            .onChange(of: imageItem) { _, newItem in handleImageItemChange(newItem) }
            .onChange(of: videoItem) { _, newItem in handleVideoItemChange(newItem) }
            .onChange(of: mode) { _, newMode in handleModeChange(newMode) }
            .onChange(of: videoURL) { _, newURL in handleVideoURLChange(newURL) }
            .onChange(of: source) { _, newSource in handleSourceChange(newSource) }
            .onChange(of: scenePhase) { _, phase in handleScenePhaseChange(phase) }
    }

    /// Raw pipeline output: the exact 640x640 tensor handed to the model, plus every
    /// detection produced before OCR. Comparing these with the PC run isolates
    /// "wrong tensor" from "wrong decode" without recompiling.
    @ViewBuilder
    private var diagnosticsPanel: some View {
        if showDiagnostics, source != .camera {
            VStack(alignment: .leading, spacing: 6) {
                Text("Detection diagnostics · conf \(String(format: "%.2f", confidenceThreshold)) · IoU \(String(format: "%.2f", nmsIoU)) · raw boxes \(rawDetections.count)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                // Which detector implementation actually ran, and the best raw anchor
                // score before the threshold (ONNX pose only). On a device where the PC
                // script detects the same image, these two values locate the failure:
                // Core ML name → the ONNX path never compiled in / failed to init;
                // top score ≈ 0 → the model never saw a plate-like input (wrong
                // preprocessing/orientation on device); top score ≥ 0.25 → the model
                // sees the plate and the decode/validation side must be dropping it.
                // The detector identity is a German-path diagnostic only; the US
                // pipeline has no ONNX detector to triage, so hide it there.
                if plateRegion == .germany {
                    Text("Detector \(detectorTriage)")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.tertiary)
                }
                if let debugSnapshotImage {
                    Image(uiImage: debugSnapshotImage)
                        .resizable()
                        .scaledToFit()
                        .frame(height: 140)
                        .overlay(RoundedRectangle(cornerRadius: 6)
                            .stroke(Color.secondary, lineWidth: 0.5))
                    Text("↑ 640 input to the model").font(.caption2).foregroundStyle(.tertiary)
                }
                ForEach(Array(rawDetections.enumerated()), id: \.offset) { pair in
                    Text("#\(pair.offset + 1) conf \(String(format: "%.3f", pair.element.confidence))"
                         + " box(\(String(format: "%.3f", pair.element.rect.minX)),\(String(format: "%.3f", pair.element.rect.minY))"
                         + " \(String(format: "%.3f", pair.element.rect.width))x\(String(format: "%.3f", pair.element.rect.height)))"
                         + " kp\(pair.element.keypoints?.count ?? 0)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal)
        }
    }

    @ViewBuilder
    private var errorText: some View {
        if let message = errorMessage {
            Text(message).font(.footnote).foregroundStyle(.red).padding(.horizontal)
        }
    }

    @ViewBuilder
    private var settingsOverlay: some View {
        if showSettings {
            ZStack(alignment: .bottom) {
                Color.black.opacity(0.4)
                    .ignoresSafeArea()
                    .onTapGesture { withAnimation { showSettings = false } }
            SettingsSheet(mode: $mode,
                          flipLetterbox: $flipLetterbox,
                          confidenceThreshold: $confidenceThreshold,
                          nmsIoU: $nmsIoU,
                          videoSampleLimit: $videoSampleLimit,
                          showDiagnostics: $showDiagnostics,
                          enhancements: $enhancements,
                          controller: cameraController) { withAnimation { showSettings = false } }
                    .padding(.horizontal, 4)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
    }

    // MARK: - Change handlers

    private func handleImageItemChange(_ newItem: PhotosPickerItem?) {
        guard let newItem else { return }
        loadTask?.cancel()
        loadTask = Task { await runImage(newItem) }
    }

    private func handleVideoItemChange(_ newItem: PhotosPickerItem?) {
        guard let newItem else { return }
        loadTask?.cancel()
        loadTask = Task { await runVideo(newItem) }
    }

    private func handleModeChange(_ newMode: RecognitionMode) {
        cameraController.mode = newMode
    }

    private func handleFlipLetterboxChange(_ newValue: Bool) {
        recognizer.flipLetterbox = newValue
    }

    /// Push the enhancement switches into the SDK: the live camera shares this same
    /// recognizer instance, so one assignment covers image, video and camera.
    private func handleEnhancementsChange(_ newValue: RecognitionEnhancements) {
        recognizer.enhancements = newValue
    }

    /// Switching region swaps the analyzer behind the shared camera funnel. Results from
    /// the previous region are meaningless for the new one, so every derived UI state is
    /// cleared and any in-flight media pass is cancelled before the swap.
    private func handlePlateRegionChange(_ newRegion: PlateRegion) {
        loadTask?.cancel()
        loadTask = nil
        isBusy = false
        results = []
        videoSamples = []
        rawDetections = []
        debugSnapshotImage = nil
        displayImage = nil
        imageData = nil
        videoURL = nil
        videoProgress = 0
        lastDetectionCount = 0
        errorMessage = nil
        player?.pause()
        player = nil
        isPlaying = false
        // Drop any US cross-frame votes from before the switch so a plate seen in
        // the previous session cannot be counted into the new one.
        usRecognizer.resetVoting()
        cameraController.setRecognizer(newRegion == .germany ? recognizer : usRecognizer)
    }

    private func handleVideoURLChange(_ newURL: URL?) {
        player?.pause()
        isPlaying = false
        if let newURL {
            player = AVPlayer(url: newURL)
        } else {
            player = nil
        }
    }

    private func handleSourceChange(_ newSource: MediaSource) {
        if newSource != .video {
            player?.pause()
            isPlaying = false
        }
        // A media pass belongs to the tab it was started from. Leaving that tab cancels it,
        // so a photo/video pass can no longer write its results into another tab's state
        // (and 识别中… no longer survives a tab switch).
        if loadTask != nil {
            loadTask?.cancel()
            loadTask = nil
            isBusy = false
        }
        // Camera session follows the selected source: (re)start on the camera tab,
        // suspend when leaving it. Keeps the preview layer mounted (no black flash).
        if newSource == .camera {
            Task { await cameraController.setup() }
        } else {
            cameraController.suspendSession()
        }
    }

    private func handleScenePhaseChange(_ phase: ScenePhase) {
        if phase == .background {
            cameraController.suspendSession()
        } else if phase == .active {
            if source == .camera { Task { await cameraController.setup() } }
        }
    }

    private func initialSetup() async {
        // `.task` runs AFTER the first frame is drawn — Apple's recommended place
        // for expensive initialization ("Reducing your app's launch time"). The
        // PaddleOCR graph loads on its private serial queue; the first recognition
        // awaits that same one-time load if the user starts before it finishes.
        Task.detached(priority: .utility) { await PaddleOCR.prewarm() }
        // Kick the camera session once at launch when we open on the camera tab.
        if source == .camera { await cameraController.setup() }
        // First launch of this install: present the bottom user-agreement sheet.
        if !hasAcceptedUserAgreement { showUserAgreement = true }
    }

    /// Apple's "Extending your app's background execution time": the system suspends
    /// an app ~5 s after it enters the background, so a finite-length task that must
    /// finish needs `beginBackgroundTask`, requested BEFORE entering the background
    /// and always paired with `endBackgroundTask` (otherwise the watchdog kills the
    /// app). A video pass samples `videoSampleLimit` frames and easily exceeds that
    /// window if the user locks the screen mid-recognition.
    @MainActor
    private func beginBackgroundExecution(_ name: String) -> UIBackgroundTaskIdentifier {
        UIApplication.shared.beginBackgroundTask(withName: name) {
            // Expiry is handled by the pass itself: `Task.checkCancellation` and
            // the scenePhase / tab-switch observers cancel it. The matching
            // `endBackgroundTask` runs from the caller's `defer` in all cases.
        }
    }

    @MainActor
    private func endBackgroundExecution(_ identifier: UIBackgroundTaskIdentifier) {
        guard identifier != .invalid else { return }
        UIApplication.shared.endBackgroundTask(identifier)
    }

    // MARK: - Expanded-portrait title bar

    /// Expanded portrait keeps a slim title bar with the region (DE/US) dropdown only.
    /// The Camera / Photos / Video switcher and Start/Pause/Stop are system ToolbarItems,
    /// so they are NOT drawn here (the system lays them out in the top bar in portrait
    /// and in the vertical bar in landscape / on the outer display).
    private var duoTopBar: some View {
        HStack {
            self.regionMenu()
            Spacer(minLength: 0)
        }
        .padding(.horizontal)
        .padding(.top, 4)
        .padding(.bottom, 8)
        .background(Color(.systemBackground))
        .overlay(alignment: .bottom) { Divider().opacity(0.35) }
    }

    /// Region (DE/US) dropdown, shared by all three layouts.
    private func regionMenu(titleFont: Font = .headline.bold()) -> some View {
        Menu {
            ForEach(PlateRegion.allCases) { region in
                Button {
                    withAnimation { plateRegion = region }
                } label: {
                    // Plain text only: no leading icon and a compact type
                    // size, so the dropdown stays a lightweight switcher.
                    Text(region.menuTitle)
                        .font(.subheadline)
                }
            }
        } label: {
            HStack(spacing: 5) {
                Text("Plate Recognition · \(plateRegion.shortTitle)")
                    .font(titleFont)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                Image(systemName: "chevron.down")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(.secondary)
            }
            .contentShape(Rectangle())
        }
    }

    // MARK: - Media preview

    /// `cameraHeight` lets the expanded Duo pane grow the preview to fill the taller
    /// left screen; the folded single-column layout keeps the original 470pt.
    @ViewBuilder
    private func mediaPreview(cameraHeight: CGFloat = 470) -> some View {
        VStack(spacing: 0) {
            // The camera view stays mounted across media-source switches so its
            // AVCaptureVideoPreviewLayer (and the configured session) are never torn down
            // and rebuilt — that rebuild was the source of the black flash on return. When
            // another source is selected it collapses to zero height and is hidden, and the
            // session is suspended (so the green camera indicator goes away). Lifecycle is
            // driven by the `source` / `scenePhase` observers below, not by this view's
            // mount/unmount.
            CameraView(controller: cameraController)
                // Stable identity across Duo layout switches: changing the surrounding
                // HStack/VStack must not rebuild AVCaptureVideoPreviewLayer (black flash).
                .id("live-camera-preview")
                .frame(height: source == .camera ? cameraHeight : 0)
                .opacity(source == .camera ? 1 : 0)
                .allowsHitTesting(source == .camera)
                .clipShape(RoundedRectangle(cornerRadius: 16))
                .padding(.horizontal)
            // Straight iPhone: PRE-Duo transport row below the preview. On Duo the
            // controls are system ToolbarItems, so no duplicate row is drawn there.
            if !isDuoDevice, source == .camera {
                CameraControls(controller: cameraController)
            }
            if source == .image { imagePreview }
            if source == .video { videoPreview }
        }
    }

    @ViewBuilder
    private var imagePreview: some View {
        if let uiImage = displayImage {
            Image(uiImage: uiImage)
                .resizable()
                .scaledToFit()
                .clipShape(RoundedRectangle(cornerRadius: 16))
                // Overlay maps normalized boxes onto the scaled-to-fit image, so the
                // tint tracks the plate exactly (no rotation/scale drift).
                .overlay { PlateQuadOverlay(results: results, imageSize: uiImage.size) }
                .padding(.horizontal)
        } else {
            PhotosPicker(selection: $imageItem, matching: .images) {
                uploadTile(title: "Tap to select an image", subtitle: "Choose a photo with a license plate from your library")
            }
            .buttonStyle(.plain)
            .padding(.horizontal)
        }
    }

    @ViewBuilder
    private var videoPreview: some View {
        if let currentPlayer = player {
            VideoPlayerCard(player: currentPlayer,
                            samples: videoSamples,
                            results: results,
                            isPlaying: $isPlaying)
                .padding(.horizontal)
        } else {
            PhotosPicker(selection: $videoItem, matching: .videos) {
                uploadTile(title: "Tap to select a video", subtitle: "Choose a short video with a license plate from your library")
            }
            .buttonStyle(.plain)
            .padding(.horizontal)
        }
    }

    // MARK: - Video player card

    /// AVPlayerLayer preview + transport button, kept as a standalone view so the
    /// `player` binding is unwrapped exactly once (the previous inline `guard let player`
    /// / `if let player` re-unwrapped an already non-optional value).
    private struct VideoPlayerCard: View {
        let player: AVPlayer
        let samples: [PlateVideoSample]
        /// Majority-voted readings, passed to the overlay so labels stay stable across
        /// neighbouring sampled frames (the aggregate result list is not drawn directly).
        let results: [PlateResult]
        @Binding var isPlaying: Bool

        var body: some View {
            ZStack(alignment: .topTrailing) {
                VideoPlatePreview(player: player, samples: samples, results: results)
                    .frame(height: 340)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                Button(action: togglePlayback) {
                    Image(systemName: isPlaying ? "pause.circle.fill" : "play.circle.fill")
                        .font(.system(size: 30))
                        .symbolRenderingMode(.palette)
                        .foregroundStyle(.white, .black.opacity(0.45))
                }
                .padding(10)
            }
            .onReceive(NotificationCenter.default.publisher(for: .AVPlayerItemDidPlayToEndTime)) { note in
                // Keep the transport icon in sync when the clip finishes on its own.
                if (note.object as? AVPlayerItem) == player.currentItem {
                    isPlaying = false
                }
            }
        }

        private func togglePlayback() {
            if player.rate == 0 {
                // Parked at the end (or not yet started): rewind, then play.
                if let item = player.currentItem,
                   item.duration.flags.contains(.valid),
                   CMTimeCompare(item.currentTime(), item.duration) >= 0 {
                    player.seek(to: .zero)
                }
                player.play()
                isPlaying = true
            } else {
                player.pause()
                isPlaying = false
            }
        }
    }

    private func uploadTile(title: String, subtitle: String) -> some View {
        VStack(spacing: 12) {
            RoundedRectangle(cornerRadius: 16)
                .strokeBorder(style: StrokeStyle(lineWidth: 2, dash: [8]))
                .foregroundStyle(.gray)
                .frame(height: 200)
                .overlay {
                    VStack(spacing: 10) {
                        Image(systemName: "photo.on.rectangle.angled")
                            .font(.system(size: 30)).foregroundStyle(appAccent)
                        Text(title).font(.subheadline.bold()).foregroundStyle(.secondary)
                        Text(subtitle).font(.caption).foregroundStyle(.tertiary)
                    }
                }
        }
    }

    // MARK: - Results

    @ViewBuilder
    private var resultsSection: some View {
        if source == .camera {
            CameraResultsView(controller: cameraController,
                              isUS: plateRegion == .unitedStates)
        } else if !results.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text("Recognized \(results.count) plates").font(.headline)
                    Spacer(minLength: 0)
                    // Padded + contentShape so the tap target is larger than the glyphs
                    // (plain text buttons are hard to hit; Apple recommends ≥44pt).
                    Button { clearResults() } label: {
                        Text("Choose again")
                            .font(.subheadline)
                            .foregroundStyle(appAccent)
                            .padding(.vertical, 10)
                            .padding(.horizontal, 6)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal)
                ForEach(Array(results.enumerated()), id: \.element.id) { pair in
                    PlateCardView(result: pair.element, index: pair.offset + 1,
                                  isUS: plateRegion == .unitedStates)
                        .padding(.horizontal)
                }
            }
        } else if isBusy {
            // Video recognition streams a progress callback (0...1); show it so a slow
            // sample pass does not look hung. Image recognition has no progress source.
            let label = source == .video
                ? String(format: "Recognizing video… %.0f%%", videoProgress * 100)
                : "Recognizing…"
            ProgressView(label)
                .padding(.horizontal)
        } else if (source == .image && displayImage != nil) || (source == .video && videoURL != nil) {
            // Media loaded but nothing recognized → give explicit feedback so it does not
            // look like "nothing happened". Show the detection count: >0 means the model
            // found candidates but OCR/validation rejected them. The detector identity +
            // best raw anchor score triages "nothing shows up on device but the PC script
            // works" in one line: a Core ML name here means the ONNX path never compiled
            // in / failed to init; a near-zero top score means the model never saw a
            // plate-like input (preprocessing/orientation), not a threshold problem.
            VStack(alignment: .leading, spacing: 8) {
                Text(lastDetectionCount > 0
                     ? "No plate recognized: the model found \(lastDetectionCount) candidate box(es), but OCR did not confirm them (try a different recognition mode)."
                     : "No plate detected. Try different media or a different recognition mode.")
                    .font(.footnote).foregroundStyle(.secondary)
                if plateRegion == .germany {
                    Text("Detector: \(detectorTriage)")
                        .font(.caption.monospacedDigit()).foregroundStyle(.tertiary)
                }
                // The reselection button must be reachable here too: with no results the
                // list above never renders, which previously left the loaded photo/video
                // stuck on screen until the app was restarted.
                // Padded + contentShape so the tap target is larger than the glyphs
                // (plain text buttons are hard to hit; Apple recommends ≥44pt).
                Button { clearResults() } label: {
                    Text("Choose again")
                        .font(.subheadline)
                        .foregroundStyle(appAccent)
                        .padding(.vertical, 10)
                        .padding(.horizontal, 6)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal)
        }
    }

    /// Detector identity + best raw anchor score, for the on-device triage lines. The
    /// score only exists on the ONNX pose detector (see `LicensePlateRecognizer`).
    private var detectorTriage: String {
        if plateRegion == .unitedStates {
            return USPlateRecognitionService.detectorInfo + " · OCR PaddleOCR (PaddleLite)"
        }
        var text = recognizer.detectorInfo
        #if canImport(onnxruntime) || canImport(onnxruntime_mobile_objc) || canImport(onnxruntime_objc)
        if let score = recognizer.detectorTopScore {
            text += String(format: " · top score %.2f", score)
        }
        #endif
        text += " · OCR \(PaddleOCR.displayName)"
        if !PaddleOCR.isAvailable {
            text += " · \(PaddleOCRResources.statusDescription)"
        }
        // Full-dictionary greedy reading is a cleaning-quality signal, not a
        // candidate. Surface it only in the diagnostics panel.
        if showDiagnostics, let note = PaddleOCRDiagnostics.summary {
            text += " · \(note)"
        }
        // Seal-detection triage: every candidate the cleaner saw, the gate that
        // blocked it, and its geometry. Read-only — shown only with diagnostics on.
        if showDiagnostics, let note = PlateCleanerDiagnostics.summary {
            text += " · \(note)"
        }
        return text
    }

    private func clearResults() {
        // Stop a running pass first, otherwise it would repopulate `results` after the
        // user cleared them (the "Choose again did nothing" case).
        loadTask?.cancel()
        loadTask = nil
        // Remove the temp copy the video import created so repeated selections don't
        // accumulate .mov files in the system temporary directory.
        if let url = videoURL { try? FileManager.default.removeItem(at: url) }
        results = []
        imageData = nil
        displayImage = nil
        videoURL = nil
        player?.pause()
        player = nil
        videoSamples = []
        lastDetectionCount = 0
        isBusy = false
    }

    // MARK: - Run

    /// Decodes `data` straight into an upright, working-size `CGImage`.
    ///
    /// `kCGImageSourceCreateThumbnailFromImageAlways` forces a real decode (instead of a
    /// cached embedded thumbnail), `kCGImageSourceCreateThumbnailWithTransform` bakes the
    /// EXIF orientation into the pixels, and `kCGImageSourceThumbnailMaxPixelSize` caps the
    /// long edge — the same 3840-px working size `LicensePlateRecognizer` clamps to anyway.
    /// The image is never upscaled: ImageIO only shrinks.
    private static func uprightCGImage(from data: Data, maxPixelSize: Int = 3840) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize
        ]
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
    }

    @MainActor
    private func runImage(_ item: PhotosPickerItem) async {
        // Keep a finite-length background assertion for the whole pass (see
        // `beginBackgroundExecution`); `defer` also covers every early return.
        let backgroundTask = beginBackgroundExecution("plateOCR.image")
        defer { endBackgroundExecution(backgroundTask) }
        // Clear the selection once we've consumed it, so re-selecting the same asset
        // (a common re-test) produces a fresh change and re-triggers recognition.
        defer { if imageItem == item { imageItem = nil } }
        // Claim the busy flag up front: the import/decode below can fail early, and if a
        // superseded pass already set `isBusy` (its CancellationError handler deliberately
        // leaves it alone because "the replacement owns it"), a failure here is the last
        // writer — it must clear the flag or 识别中… would stick forever.
        isBusy = true
        do {
            guard let data = try await item.loadTransferable(type: Data.self) else {
                guard !Task.isCancelled else { return }
                isBusy = false
                errorMessage = "Could not read the image"
                return
            }
            // Decode once with ImageIO: it applies the EXIF orientation and downscales to the
            // pipeline's working size in the same pass, so the displayed image and the image
            // the detector sees share one coordinate space. The previous
            // `UIImage(data:)` + full-size `UIGraphicsImageRenderer` round-trip decoded the
            // photo twice and allocated a second full-resolution bitmap (≈190 MB for 48 MP).
            guard let oriented = Self.uprightCGImage(from: data) else {
                guard !Task.isCancelled else { return }
                isBusy = false
                errorMessage = "Could not read the image"
                return
            }
            guard !Task.isCancelled else { return }
            imageData = data
            displayImage = UIImage(cgImage: oriented)
            videoURL = nil
            videoSamples = []
            results = []
            lastDetectionCount = 0
            errorMessage = nil
            let frame: PlateFrameResult
            if plateRegion == .germany {
                recognizer.captureDebugSnapshot = showDiagnostics
                // Wrap the upright CGImage in the SDK's input CVPixelBuffer (NV12 by
                // default) and enter the buffer-only public API. `tiled` adds a second
                // pass for plates too small at full-frame scale.
                let buffer = try PlatePixelBufferFactory.makeBuffer(from: oriented,
                                                                    format: recognizer.inputPixelFormat)
                frame = try await recognizer.recognize(in: buffer, orientation: .up,
                                                       mode: mode, tiled: true)
            } else {
                // The US SDK has no still-image entry point: reuse the same buffer
                // funnel it uses for camera frames. BGRA avoids an unnecessary 4:2:0
                // round-trip and the pixels are already upright.
                // Photos need the US multi-view vote: a single whole-frame read has
                // no cross-frame correction, so also run the camera's centre 2:1
                // strip and batch-vote both readings (state + number separately).
                let buffer = try PlatePixelBufferFactory.makeBuffer(from: oriented, format: .bgra)
                frame = try await usRecognizer.recognizeStill(buffer)
            }
            // Superseded by a newer selection: that task owns the UI state now.
            guard !Task.isCancelled else { return }
            results = frame.plates
            // Surface detection vs. OCR outcome so a silent failure is diagnosable:
            lastDetectionCount = frame.detections.count
            if showDiagnostics {
                rawDetections = frame.detections
                if plateRegion == .germany {
                    debugSnapshotImage = recognizer.debugSnapshot.map { UIImage(cgImage: $0) }
                }
            }
            isBusy = false
        } catch is CancellationError {
            // A newer selection (or 重新选择) cancelled this pass — it owns `isBusy` now, so
            // touching it here would fight the replacement task.
        } catch {
            // Same rule for a non-cancellation error thrown after cancellation: the
            // replacement task owns the busy flag and the error surface now.
            if !Task.isCancelled {
                isBusy = false
                errorMessage = error.localizedDescription
            }
        }
    }

    @MainActor
    private func runVideo(_ item: PhotosPickerItem) async {
        // Video is the long-running case: without this assertion the OS suspends
        // the app when the screen locks and the frame pass dies mid-stream.
        let backgroundTask = beginBackgroundExecution("plateOCR.video")
        defer { endBackgroundExecution(backgroundTask) }
        defer { if videoItem == item { videoItem = nil } }
        // Same contract as `runImage`: claim busy up front, clear it on every non-cancelled
        // early exit so a failing pass can never strand 识别中… on screen.
        isBusy = true
        do {
            guard let movie = try await item.loadTransferable(type: ImportedMovie.self) else {
                guard !Task.isCancelled else { return }
                isBusy = false
                errorMessage = "Could not read the video"
                return
            }
            guard !Task.isCancelled else {
                try? FileManager.default.removeItem(at: movie.url)
                return
            }
            let dst = movie.url
            if let old = videoURL, old != dst { try? FileManager.default.removeItem(at: old) }

            videoURL = dst
            imageData = nil
            displayImage = nil
            results = []
            videoSamples = []
            lastDetectionCount = 0
            errorMessage = nil
            videoProgress = 0
            let samples: [PlateVideoSample]
            if plateRegion == .germany {
                recognizer.captureDebugSnapshot = showDiagnostics
                samples = try await recognizer.recognizeVideoSamples(at: dst, mode: mode,
                                                                     maxSamples: Int(videoSampleLimit)) { progress in
                    Task { @MainActor in videoProgress = progress }
                }
            } else {
                // The US SDK has no video-file entry point. Decode a bounded number of
                // frames here and push each through the same frame adapter the camera
                // uses, keeping the sampled-frame overlay data intact.
                let frames = try await USVideoFrameSampler.sample(url: dst,
                                                                   maxSamples: Int(videoSampleLimit)) { progress in
                    Task { @MainActor in videoProgress = progress }
                }
                var collected: [PlateVideoSample] = []
                for (index, frame) in frames.enumerated() {
                    try Task.checkCancellation()
                    // Each video frame is read from BOTH the whole frame and the
                    // camera's 2:1 strip (a recorded clip has no aimed centre box,
                    // so short-circuiting on the strip could hide the real plate).
                    // Cross-frame voting happens once over the whole clip, below.
                    let result = try await usRecognizer.recognizeVideoFrame(frame.buffer)
                    collected.append(PlateVideoSample(id: index,
                                                      time: frame.time,
                                                      imageSize: frame.size,
                                                      detections: result.detections,
                                                      plates: result.plates))
                }
                samples = collected
            }
            guard !Task.isCancelled else { return }
            videoSamples = samples
            // Link the same physical car across sampled frames by box position BEFORE
            // voting. Text-level consolidation split one car into several rows when its
            // reading changed at the frame edges (enter / middle / exit), and listed
            // moving-background misreads as separate plates. Spatial tracks produce one
            // row (and one cropped image) per car with a majority-voted spelling.
            //
            // The German aggregator is unusable for US results: it votes on the full
            // text string, matches "same car" with German city codes, and drops groups
            // below 2 frames unless confidence >= 0.85 (a US confidence is a state
            // classifier score, usually well below that). US mode uses the same
            // state+number-independent vote that made the live camera accurate.
            if plateRegion == .germany {
                results = PlateVoteAggregator.consolidateVideo(samples)
            } else {
                results = USPlateRecognitionService.consolidateVideo(samples)
            }
            lastDetectionCount = samples.reduce(0) { $0 + $1.detections.count }
            isBusy = false
        } catch is CancellationError {
            // Superseded — see `runImage`.
        } catch {
            if !Task.isCancelled {
                isBusy = false
                errorMessage = error.localizedDescription
            }
        }
    }
}

// MARK: - Source segmented control (拍照 / 相册 / 视频)

/// Vertical variant for the folded Duo control rail. Three stacked icon+label buttons;
/// the selected one uses the accent colour. Kept separate from `SourceSegment` so the
/// horizontal bar used by the expanded layouts is untouched.
private struct RailSourceSegment: View {
    @Binding var selection: MediaSource

    private let order: [MediaSource] = [.camera, .image, .video]
    private let labels: [MediaSource: String] = [
        .camera: "Camera", .image: "Photos", .video: "Video"
    ]
    private let icons: [MediaSource: String] = [
        .camera: "camera", .image: "photo.on.rectangle", .video: "video.fill"
    ]

    var body: some View {
        VStack(spacing: 4) {
            ForEach(order, id: \.self) { src in
                Button { selection = src } label: {
                    VStack(spacing: 3) {
                        Image(systemName: icons[src] ?? "")
                            .font(.system(size: 17, weight: .semibold))
                        Text(labels[src] ?? "")
                            .font(.caption2.weight(.semibold))
                            .lineLimit(1)
                    }
                    .foregroundStyle(selection == src ? appAccent : Color.secondary)
                    .frame(maxWidth: .infinity, minHeight: 52)
                    .background(selection == src
                                ? Color(.tertiarySystemBackground)
                                : Color.clear,
                                in: RoundedRectangle(cornerRadius: 12))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
    }
}

private struct SourceSegment: View {
    @Binding var selection: MediaSource

    private let order: [MediaSource] = [.camera, .image, .video]
    private let labels: [MediaSource: String] = [
        .camera: "Camera", .image: "Photos", .video: "Video"
    ]
    private let icons: [MediaSource: String] = [
        .camera: "camera", .image: "photo.on.rectangle", .video: "video.fill"
    ]

    private var index: Int { order.firstIndex(of: selection) ?? 0 }

    var body: some View {
        GeometryReader { geo in
            let pad: CGFloat = 4
            let colW = (geo.size.width - pad * 2) / 3
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 11)
                    .fill(Color(.secondarySystemBackground))
                    .frame(width: colW, height: geo.size.height - pad * 2)
                    .offset(x: pad + CGFloat(index) * colW)
                    .animation(.spring(response: 0.3, dampingFraction: 0.7), value: index)
                HStack(spacing: 0) {
                    ForEach(order, id: \.self) { src in
                        Button {
                            selection = src
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: icons[src] ?? "")
                                Text(labels[src] ?? "").lineLimit(1)
                            }
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(selection == src ? appAccent : .secondary)
                            .frame(maxWidth: .infinity)
                        }
                    }
                }
                .padding(pad)
            }
            .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
        }
        .frame(height: 44)
    }
}

// MARK: - Bottom settings sheet

private struct SettingsSheet: View {
    @Binding var mode: RecognitionMode
    @Binding var flipLetterbox: Bool
    @Binding var confidenceThreshold: Double
    @Binding var nmsIoU: Double
    @Binding var videoSampleLimit: Double
    @Binding var showDiagnostics: Bool
    @Binding var enhancements: RecognitionEnhancements
    /// Camera controller, so the sheet can toggle the on-device diagnostic echo
    /// (`debugEchoEnabled`) that reveals whether the frame fed to detection matches the
    /// displayed preview — the key to diagnosing the "plate box in the wrong place" report.
    let controller: CameraController
    var onDone: () -> Void

    /// Debug-only options (RGB/BGR channel order) are collapsed by default so the sheet's
    /// first screen stays focused on the controls a normal user needs.
    @State private var showDebug = false

    var body: some View {
        VStack(spacing: 12) {
            Capsule().fill(Color(.systemGray4))
                .frame(width: 38, height: 5)
                .padding(.top, 8)
            Text("Advanced Settings").font(.headline)
                .frame(maxWidth: .infinity, alignment: .leading)
            Text("Common parameters are up front; the rest are advanced (defaults are fine)")
                .font(.caption).foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)

            // The sheet has more rows than an iPhone SE screen can hold. A plain VStack
            // simply overflowed — the Done button and the last switches were off-screen and
            // unreachable. The ScrollView is the flexible element of this VStack, so it
            // absorbs the overflow and keeps the button pinned at the bottom.
            ScrollView {
                VStack(spacing: 12) {
                    settingRow(title: "Detection Confidence", subtitle: "App default 0.35 (PC reference 0.25); lower recalls more, higher is stricter") {
                        sliderRow(value: $confidenceThreshold, range: 0.05...0.9, step: 0.05, format: "%.2f")
                    }

                    settingRow(title: "NMS IoU", subtitle: "PC reference value 0.7; too low merges neighboring plates into one") {
                        sliderRow(value: $nmsIoU, range: 0.1...0.9, step: 0.05, format: "%.2f")
                    }

                    DisclosureGroup("Debug Options", isExpanded: $showDebug) {
                        VStack(spacing: 12) {
                            settingRow(title: "Recognition Mode", subtitle: "Fast: single inference; Accurate: three crops + wider CTC search (~4.7x slower, higher recall)") {
                                Picker("Recognition Mode", selection: $mode) {
                                    Text("Fast").tag(RecognitionMode.fast)
                                    Text("Accurate").tag(RecognitionMode.accurate)
                                }
                                .pickerStyle(.segmented)
                                .tint(appAccent)
                            }
                            settingRow(title: "Video Sample Frames", subtitle: "PC processes every frame; mobile defaults to 50 frames; adjust by video length") {
                                sliderRow(value: $videoSampleLimit, range: 10...180, step: 10, format: "%.0f")
                            }
                            settingRow(title: "Detection Diagnostics", subtitle: "Show the 640 input image fed to the model and raw boxes/confidence") {
                                Toggle("", isOn: $showDiagnostics)
                            }
                            settingRow(title: "Letterbox Buffer Orientation",
                                       subtitle: "Forward (same as PC, default) / Reverse; switch to Reverse if boxes are mirrored vertically") {
                                Picker("Letterbox Orientation", selection: $flipLetterbox) {
                                    Text("Forward").tag(true)
                                    Text("Reverse").tag(false)
                                }
                                .pickerStyle(.segmented)
                                .tint(appAccent)
                            }
                            settingRow(title: "Diagnostic Echo", subtitle: "Show the raw frame + boxes fed to detection in a preview corner, for troubleshooting alignment/rotation") {
                                Toggle("", isOn: Binding(
                                    get: { controller.debugEchoEnabled },
                                    set: { controller.debugEchoEnabled = $0 }))
                            }
                        }
                        .padding(.top, 10)
                    }
                    .tint(.secondary)
                    .font(.subheadline)
                    .padding(14)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))

                    VStack(alignment: .leading, spacing: 8) {
                        Toggle(isOn: $enhancements.isEnabled) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Enhanced Recognition (SDK Enhanced Mode)")
                                Text("Fold-aware ranking · Strict numeric-part validation · Keypoint quad overlay · Image cleanup")
                                    .font(.caption2).foregroundStyle(.secondary)
                            }
                        }
                        if enhancements.isEnabled {
                            VStack(alignment: .leading, spacing: 6) {
                                Toggle("Fold-aware ranking (fix 3-digit / E·H misreads)",
                                       isOn: $enhancements.foldAwareScoring)
                                Toggle("Strict numeric-part validation (reject leading zeros)",
                                       isOn: $enhancements.strictNumericPart)
                                Toggle("Keypoint quad overlay (use pose corners)",
                                       isOn: $enhancements.keypointQuads)
                                // Was missing from the sheet, so the one stage that changes
                                // the pixels fed to OCR could not be isolated on device.
                                Toggle("Image cleanup (mask EU blue strip / inspection sticker)",
                                       isOn: $enhancements.plateImageCleaning)
                            }
                            .font(.footnote)
                            .padding(.top, 8)
                        }
                    }
                    .padding(14)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
                }
                .padding(.bottom, 4)
            }
            .scrollBounceBehavior(.basedOnSize)

            // Styling lives INSIDE the label: `Button("Done"){...}.frame(...)` keeps the
            // tappable area at the text itself, so taps on the padded/background part of
            // the wide button did nothing. With the modifiers on the label (plus an
            // explicit contentShape covering the padded rect) the whole pill is tappable.
            Button {
                onDone()
            } label: {
                Text("Done")
                    .font(.headline.bold())
                    .frame(maxWidth: .infinity)
                    .padding(14)
                    .background(appAccent, in: RoundedRectangle(cornerRadius: 14))
                    .foregroundStyle(.white)
                    .contentShape(RoundedRectangle(cornerRadius: 14))
            }
            .buttonStyle(.plain)
        }
        .padding(20)
        .background(Color(.systemBackground), in: RoundedRectangle(cornerRadius: 24, style: .continuous))
        .shadow(color: .black.opacity(0.2), radius: 20, y: -8)
    }

    /// Vertical layout: title + description on top, control on the row below. This keeps
    /// the explanatory text readable instead of squeezing it into a narrow left column.
    private func settingRow<Content: View>(title: String, subtitle: String,
                                           @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.subheadline)
                Text(subtitle).font(.caption2).foregroundStyle(.secondary)
            }
            HStack {
                Spacer(minLength: 0)
                content()
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
    }

    /// Full-width slider with its current value shown above it.
    private func sliderRow(value: Binding<Double>, range: ClosedRange<Double>,
                           step: Double, format: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(String(format: format, value.wrappedValue))
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
            Slider(value: value, in: range, step: step)
                .tint(appAccent)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - German-plate result card

/// Renders a German plate the way the HTML mockup does: blue EU strip (stars + D),
/// white field with bold plate text, and an optional年检圆章 (E / H suffix).
private struct GermanPlateView: View {
    let text: String

    private var hasSeal: Bool { text.hasSuffix("E") || text.hasSuffix("H") }

    var body: some View {
        HStack(spacing: 0) {
            VStack(spacing: 0) {
                Text("★★★★★").font(.system(size: 4)).foregroundStyle(Color(red: 1, green: 0.83, blue: 0))
                Text("★★★★★").font(.system(size: 4)).foregroundStyle(Color(red: 1, green: 0.83, blue: 0))
                Text("D").font(.system(size: 9, weight: .bold)).foregroundStyle(.white)
            }
            .frame(width: 18)
            .background(Color(red: 0.04, green: 0.23, blue: 0.57))

            Text(text)
                .font(.system(size: 17, weight: .bold, design: .default))
                .foregroundStyle(.black)
                .padding(.horizontal, 8)
                .frame(height: 30)
                .background(Color.white)

            if hasSeal {
                Circle()
                    .fill(Color.clear)
                    .frame(width: 16, height: 16)
                    .overlay(
                        Circle()
                            .fill(AngularGradient(colors: [.red, .orange, .blue, .green, .red],
                                                 center: .center))
                            .overlay(Circle().stroke(.white, lineWidth: 2))
                    )
                    .padding(.trailing, 5)
            }
        }
        .frame(height: 30)
        .clipShape(RoundedRectangle(cornerRadius: 6))
        .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.gray.opacity(0.4), lineWidth: 1))
    }
}

/// Shows the actual plate region that the pose model's 4 corner keypoints cut out and
/// perspective-corrected — the same image fed to the OCR engine — instead of a synthetic
/// plate drawing. Falls back to the drawn `GermanPlateView` when no corrected image is
/// available (e.g. the detector fell back to a plain box crop, or the result came from an
/// older pipeline that does not produce one).
private struct CorrectedPlateView: View {
    let cgImage: CGImage?
    let text: String

    var body: some View {
        if let cgImage {
            Image(uiImage: UIImage(cgImage: cgImage))
                .resizable()
                .interpolation(.medium)
                .scaledToFit()
                .frame(height: 44)
                .background(Color.white)
                .clipShape(RoundedRectangle(cornerRadius: 6))
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.gray.opacity(0.4), lineWidth: 1))
        } else {
            GermanPlateView(text: text)
        }
    }
}

private struct ConfidenceBar: View {
    let value: Float

    var body: some View {
        GeometryReader { geo in
            Capsule().fill(Color(.systemGray5))
                .overlay(alignment: .leading) {
                    Capsule().fill(Color.green)
                        .frame(width: max(0, min(geo.size.width, geo.size.width * CGFloat(value))))
                }
        }
        .frame(height: 5)
    }
}

/// US readings arrive as one "State PLATE" string (e.g. "New York ABC1234"). Split on
/// the LAST space so multi-word state names stay intact; the trailing token is the plate.
private func splitUSReading(_ text: String) -> (state: String, plate: String) {
    guard let split = text.lastIndex(of: " ") else { return (text, "") }
    return (String(text[..<split]), String(text[text.index(after: split)...]))
}

/// One recognition result rendered as a card: stable plate colour swatch (matches the
/// on-screen overlay), German-plate visual, index, confidence and candidates.
private struct PlateCardView: View {
    let result: PlateResult
    let index: Int
    /// US cards show only the state name and plate number on two lines; German cards
    /// keep the original metadata layout.
    let isUS: Bool

    private var paletteColor: PlateOverlayColor {
        PlateOverlayPalette.color(forText: result.text, box: result.boundingBox)
    }
    private var color: Color { Color(paletteColor.cgColor) }

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            RoundedRectangle(cornerRadius: 4)
                .fill(color)
                .frame(width: 8, height: 44)
            CorrectedPlateView(cgImage: result.correctedPlateImage,
                               text: result.text)
                .frame(width: 132)
            if isUS {
                // Only the two fields the user actually needs. Dropping the
                // frames/%/candidates row gives each line the full card width,
                // so neither the state nor the plate is ever clipped.
                let parts = splitUSReading(result.text)
                VStack(alignment: .leading, spacing: 4) {
                    Text(parts.state)
                        .font(.system(size: 15, weight: .semibold))
                        .fixedSize(horizontal: false, vertical: true)
                    if !parts.plate.isEmpty {
                        Text(parts.plate)
                            .font(.system(size: 18, weight: .bold, design: .monospaced))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            } else {
                VStack(alignment: .leading, spacing: 4) {
                    Text(result.text)
                        .font(.system(size: 15, weight: .semibold, design: .monospaced))
                        .minimumScaleFactor(0.7)
                        .fixedSize(horizontal: false, vertical: true)
                        .lineLimit(2)
                    HStack(spacing: 8) {
                        Text("#\(index)").font(.caption2).foregroundStyle(.secondary)
                        if result.votes > 1 {
                            Text("\(result.votes) frames").font(.caption2).foregroundStyle(.tertiary)
                        }
                        Text("\(Int(result.confidence * 100))%")
                            .font(.caption2).foregroundStyle(.secondary)
                    }
                    ConfidenceBar(value: result.confidence)
                    if result.candidates.count > 1 {
                        Text("Candidates: " + result.candidates.prefix(3).map(\.text).joined(separator: " / "))
                            .font(.caption2).foregroundStyle(.tertiary)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }
}

/// Live camera results, shown as a persistent, newest-first history list below the
/// preview. Each entry is a plate the SDK actually recognised; the current frame's plates
/// are already boxed on the video, so the list carries the rolling log.
struct CameraResultsView: View {
    let controller: CameraController
    /// US history cards show only state + plate on two lines; German cards keep metadata.
    let isUS: Bool

    /// `fileprivate` on purpose: the sibling `HistoryCardView` in this file formats its
    /// timestamp with the same formatter, and `private` would hide it from that type.
    fileprivate static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()

    /// Rows rendered at most. The aggregator keeps up to 300 entries (so the count in the
    /// header stays honest), but the camera tab sits below a live preview and is re-rendered
    /// while plates are in view — building 300 rows five times a second is wasted work for
    /// a list nobody scrolls that far. The newest entries are the ones that matter.
    private static let displayLimit = 50

    var body: some View {
        let history = controller.recognitionHistory
        if history.isEmpty {
            EmptyView()
        } else {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text("Recognition History (\(history.count))").font(.headline)
                    Spacer(minLength: 0)
                    // The header count is the aggregator's real total; only `displayLimit`
                    // rows are rendered, so say so instead of letting "Recognition History (180)" sit
                    // above a 50-row list that silently ends.
                    Text(history.count > Self.displayLimit
                         ? "Showing the latest \(Self.displayLimit) only"
                         : "Newest first")
                        .font(.caption).foregroundStyle(.tertiary)
                }
                .padding(.horizontal)
                // Newest first: `recognitionHistory` is appended chronologically, so reverse it.
                ForEach(Array(history.reversed().prefix(Self.displayLimit).enumerated()),
                        id: \.element.id) { pair in
                    HistoryCardView(entry: pair.element, isUS: isUS)
                        .padding(.horizontal)
                }
            }
        }
    }
}

/// One logged recognition: stable plate colour, German-plate visual, timestamp and
/// confidence — mirroring `PlateCardView` but keyed on the history entry rather than the
/// current frame's result array.
private struct HistoryCardView: View {
    let entry: CameraRecognitionLogEntry
    /// US cards show only the state name and plate number on two lines; German cards
    /// keep the original timestamp/frames/% metadata.
    let isUS: Bool

    private var paletteColor: PlateOverlayColor {
        PlateOverlayPalette.color(for: PlateOverlayPalette.key(text: entry.result.text,
                                                              box: entry.result.boundingBox))
    }
    private var color: Color { Color(paletteColor.cgColor) }

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            RoundedRectangle(cornerRadius: 4)
                .fill(color)
                .frame(width: 8, height: 44)
            // Real plate crop on the left; the recognized text gets its own line
            // so a long US reading ("California ADD0515") is never truncated by a
            // competing timestamp/percentage in the same row.
            CorrectedPlateView(cgImage: entry.result.correctedPlateImage,
                               text: entry.result.text)
                .frame(width: 132)
            if isUS {
                // US: state and plate each own a full-width line. The trailing
                // frames/%/time row is what previously squeezed the reading into
                // one clipped line ("California AD..."), so it is dropped here.
                let parts = splitUSReading(entry.result.text)
                VStack(alignment: .leading, spacing: 4) {
                    Text(parts.state)
                        .font(.system(size: 15, weight: .semibold))
                        .fixedSize(horizontal: false, vertical: true)
                    if !parts.plate.isEmpty {
                        Text(parts.plate)
                            .font(.system(size: 18, weight: .bold, design: .monospaced))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            } else {
                VStack(alignment: .leading, spacing: 4) {
                    Text(entry.result.text)
                        .font(.system(size: 15, weight: .semibold, design: .monospaced))
                        .minimumScaleFactor(0.7)
                        // Let the full reading wrap instead of hiding it behind "...".
                        .fixedSize(horizontal: false, vertical: true)
                        .lineLimit(2)
                    HStack(spacing: 8) {
                        Text("\(Int(entry.result.confidence * 100))%")
                            .font(.caption2).foregroundStyle(.secondary)
                        Text("\(entry.votes)/\(entry.totalVotes) frames")
                            .font(.caption2).foregroundStyle(.tertiary)
                        Spacer(minLength: 0)
                        Text(CameraResultsView.timeFormatter.string(from: entry.date))
                            .font(.caption2).foregroundStyle(.tertiary)
                    }
                    ConfidenceBar(value: entry.result.confidence)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
    }
}

private struct ImportedMovie: Transferable {
    let url: URL
    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(importedContentType: .movie) { received in
            let destination = FileManager.default.temporaryDirectory
                .appendingPathComponent(UUID().uuidString).appendingPathExtension("mov")
            try FileManager.default.copyItem(at: received.file, to: destination)
            return ImportedMovie(url: destination)
        }
    }
}

/// Plate overlay for an uploaded image: keeps the original detection box and adds a
/// semi-transparent solid tint plus a matching solid outline over the plate area.
struct PlateQuadOverlay: View {
    let results: [PlateResult]
    /// Pixel size of the displayed image. `scaledToFit()` letterboxes the picture inside
    /// its container, so the overlay must map onto the *fitted image rect* — mapping onto
    /// the container stretches the quads whenever the two aspect ratios differ, which
    /// reads as "the box does not line up with the plate".
    let imageSize: CGSize

    var body: some View {
        GeometryReader { geometry in
            let target = Self.fittedRect(imageSize: imageSize, in: geometry.size)
            ForEach(Array(results.enumerated()), id: \.element.id) { pair in
                let index = pair.offset
                let result = pair.element
                let tint = Color(cgColor: Self.color(for: result).cgColor)

                PlateQuadShape(quad: result.plateQuad, rect: target)
                    .fill(tint.opacity(PlateOverlayPalette.fillAlpha))
                    .overlay {
                        PlateQuadShape(quad: result.plateQuad, rect: target)
                            .stroke(tint, lineWidth: PlateOverlayPalette.strokeWidth)
                    }
                    .allowsHitTesting(false)

                Text("#\(index + 1) \(result.text)")
                    .font(.caption)
                    .padding(2)
                    .background(tint.opacity(0.95))
                    .foregroundStyle(.white)
                    .fixedSize()
                    .position(x: Self.centerX(result, in: target),
                              y: max(10, Self.topY(result, in: target) - 10))
            }
        }
    }

    /// The rect the image actually occupies inside `size` under `.scaledToFit()`.
    static func fittedRect(imageSize: CGSize, in size: CGSize) -> CGRect {
        guard imageSize.width > 0, imageSize.height > 0, size.width > 0, size.height > 0 else {
            return CGRect(origin: .zero, size: size)
        }
        let scale = min(size.width / imageSize.width, size.height / imageSize.height)
        let width = imageSize.width * scale, height = imageSize.height * scale
        return CGRect(x: (size.width - width) / 2, y: (size.height - height) / 2,
                      width: width, height: height)
    }

    static func color(for result: PlateResult) -> PlateOverlayColor {
        PlateOverlayPalette.color(for: PlateOverlayPalette.key(text: result.text, box: result.boundingBox))
    }

    /// Label anchors derived from the plate quad (not the box) so the chip sits above the
    /// tilted plate outline rather than above a taller bounding rectangle.
    private static func topY(_ result: PlateResult, in rect: CGRect) -> CGFloat {
        rect.minY + (result.plateQuad.map(\.y).min() ?? result.boundingBox.minY) * rect.height
    }

    private static func centerX(_ result: PlateResult, in rect: CGRect) -> CGFloat {
        let xs = result.plateQuad.map(\.x)
        let mid = ((xs.min() ?? result.boundingBox.minX) + (xs.max() ?? result.boundingBox.maxX)) / 2
        let x = rect.minX + mid * rect.width
        return min(max(x, 60), max(60, rect.width - 60))
    }
}

/// Draws the plate outline (the 4 pose corners, or the box corners when there are no
/// keypoints) as a filled/stroked quadrilateral. `rect` is the on-screen area the
/// normalized coordinates belong to (the fitted image rect, not the container).
struct PlateQuadShape: Shape {
    /// Normalized (top-left origin, 0...1) corner points.
    let quad: [CGPoint]
    /// On-screen rect those normalized points map into. Defaults to the whole shape frame.
    var rect: CGRect? = nil

    func path(in bounds: CGRect) -> Path {
        let target = rect ?? bounds
        var path = Path()
        let points = quad.map { CGPoint(x: target.minX + $0.x * target.width,
                                        y: target.minY + $0.y * target.height) }
        guard points.count >= 3 else { return path }
        path.addLines(points)
        path.closeSubpath()
        return path
    }
}

// MARK: - First-launch Privacy Policy sheet
//
// Inlined here (rather than in a separate file) so it is always part of this
// file's compilation unit — a standalone Swift file added via git can be missed
// by Xcode 16's file-synchronized groups until the project is restarted, which
// surfaces as "Cannot find 'UserAgreementView' in scope". Keeping the definition
// beside its only call site removes that dependency entirely.
//
// Matches the original ITL-ALPR app: titled "Privacy Policy" and rendering the
// CONTENT of the official policy PDF (hosted on alpr-sdk.itlogica.net) inline
// via PDFKit, with Agree / Decline pinned at the bottom. Acceptance persists via
// `@AppStorage` (`hasAcceptedUserAgreement`) so it shows once per install.
struct UserAgreementView: View {
    /// The official privacy-policy document (verified reachable, HTTP 200).
    private static let policyURL = URL(
        string: "https://alpr-sdk.itlogica.net/file/pdf/ITL-ALPR-APP-privacy-policy-en.pdf"
    )!

    var onAccept: () -> Void

    @State private var showDeclineAlert = false
    @State private var document: PDFDocument?
    @State private var loadFailed = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if let document {
                    PDFKitView(document: document)
                } else if loadFailed {
                    VStack(spacing: 12) {
                        Image(systemName: "wifi.exclamationmark")
                            .font(.largeTitle)
                            .foregroundStyle(.secondary)
                        Text("Couldn't load the privacy policy document.")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                        Link(Self.policyURL.absoluteString, destination: Self.policyURL)
                            .font(.footnote)
                        Button("Retry") { self.loadFailed = false; self.loadPolicy() }
                            .buttonStyle(.bordered)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    ProgressView("Loading Privacy Policy…")
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }

                Divider()

                VStack(spacing: 12) {
                    Button {
                        self.onAccept()
                    } label: {
                        Text("Agree")
                            .font(.headline)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 6)
                    }
                    .buttonStyle(.borderedProminent)

                    Button(role: .destructive) {
                        self.showDeclineAlert = true
                    } label: {
                        Text("Decline")
                    }
                }
                .padding()
            }
            .navigationTitle("Privacy Policy")
            .navigationBarTitleDisplayMode(.inline)
            .task { self.loadPolicy() }
        }
        .interactiveDismissDisabled()
        .alert("Agreement Required", isPresented: $showDeclineAlert) {
            Button("OK", role: .cancel) {}
        } message: {
            Text("You must accept the Privacy Policy to use this app.")
        }
    }

    /// Downloads the policy PDF off the main thread and parses it with PDFKit.
    private func loadPolicy() {
        let url = Self.policyURL
        Task {
            do {
                let (data, _) = try await URLSession.shared.data(from: url)
                guard let doc = PDFDocument(data: data) else {
                    throw URLError(.cannotParseResponse)
                }
                await MainActor.run {
                    self.document = doc
                    self.loadFailed = false
                }
            } catch {
                await MainActor.run { self.loadFailed = true }
            }
        }
    }
}

/// UIKit-backed, scrollable PDF renderer (PDFKit is the system-standard way to
/// display PDF content; the continuous single-page mode reads like a document).
private struct PDFKitView: UIViewRepresentable {
    let document: PDFDocument

    func makeUIView(context: Context) -> PDFView {
        let view = PDFView()
        view.autoScales = true
        view.displayMode = .singlePageContinuous
        view.displayDirection = .vertical
        view.backgroundColor = .systemBackground
        return view
    }

    func updateUIView(_ uiView: PDFView, context: Context) {
        if uiView.document !== self.document {
            uiView.document = self.document
        }
    }
}
