/*
 US Plate Recognition Service

 Bridge between the demo app and the US-plate OCRSDK (Objective-C++). The US SDK's
 public contract is frame based: `init` + `processPixelBuffer:completion:`. It has no
 still-image, video-file, orientation, mode or tiled entry points, so this file adapts
 the app's three existing sources to that single frame funnel:

   - camera: native NV12 frame, rotated here when orientation != .up (the US SDK does
     not apply orientation itself), then sent as BGRA;
   - photo: upright CGImage is already a CVPixelBuffer, sent as BGRA;
   - video: frames are decoded with AVAssetReader, the preferredTransform is baked in,
     and each frame goes through the same funnel.

 The SDK is compiled from source via the local `OCRSDK` CocoaPods pod (OCR/USPlateOCRSDK),
 so `pod install` makes `canImport(OCRSDK)` true and every Run recompiles it. If the pod
 is not installed the stub bridge is selected and recognition fails with an explicit
 error instead of breaking the German build.
 */

import Foundation
import AVFoundation
import CoreGraphics
import CoreImage
import CoreVideo
import ImageIO

/// Top-level switch rendered by the chevron menu next to the header title.
enum PlateRegion: String, CaseIterable, Identifiable {
    case germany = "Germany"
    case unitedStates = "USA"

    var id: String { rawValue }

    var menuTitle: String {
        switch self {
        case .germany: return "German plate (DE)"
        case .unitedStates: return "US plate (USA)"
        }
    }

    var shortTitle: String {
        switch self {
        case .germany: return "DE"
        case .unitedStates: return "US"
        }
    }
}

/// One plate read by the US SDK. `boundingBox` is in input-pixel coordinates with a
/// top-left origin, as returned by `OCRPlateResult.boundingBox`.
struct USPlateReading: Sendable {
    let text: String
    let confidence: Float
    let boundingBox: CGRect
    /// The real plate crop (in the SDK's pixel space), used for the history
    /// thumbnail instead of a synthetic German-plate placeholder.
    let plateImage: CGImage?

    /// Declared explicitly so SDK callback mappings always bind to this exact
    /// signature instead of relying on the synthesized memberwise initializer.
    init(text: String,
         confidence: Float,
         boundingBox: CGRect,
         plateImage: CGImage?) {
        self.text = text
        self.confidence = confidence
        self.boundingBox = boundingBox
        self.plateImage = plateImage
    }
}

/// Minimal contract the app needs from the US SDK. Kept separate from the SDK type so
/// the rest of the app compiles with or without the rebuilt framework.
protocol USPlateSDKBridging: Sendable {
    /// Camera frames need the SDK's center-plate crop; stills and extracted
    /// video frames are already full-frame and must not be cropped.
    func recognize(_ buffer: CVPixelBuffer, useCenterCrop: Bool) async throws -> [USPlateReading]
}

/// Resumes an SDK callback exactly once even if cancellation and the callback race.
/// Without this, an SDK frame that never calls back would strand `Recognizing…`.
private final class OneShotContinuation<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<Value, Error>?
    private var finished = false

    func install(_ continuation: CheckedContinuation<Value, Error>) {
        lock.lock()
        if finished {
            lock.unlock()
            continuation.resume(throwing: CancellationError())
            return
        }
        self.continuation = continuation
        lock.unlock()
    }

    func finish(_ result: Result<Value, Error>) {
        lock.lock()
        guard !finished else { lock.unlock(); return }
        finished = true
        let continuation = self.continuation
        self.continuation = nil
        lock.unlock()
        guard let continuation else { return }
        switch result {
        case .success(let value): continuation.resume(returning: value)
        case .failure(let error): continuation.resume(throwing: error)
        }
    }
}

#if canImport(OCRSDK)
import OCRSDK

/// Uses the local OCRSDK pod compiled from source, which exposes
/// `processPixelBuffer:completion:` and the `OCRPlateResult` class.
final class USPlateSDKBridge: USPlateSDKBridging, @unchecked Sendable {
    private let sdk = OCRSDK()
    private let context = CIContext(options: nil)

    func recognize(_ buffer: CVPixelBuffer, useCenterCrop: Bool) async throws -> [USPlateReading] {
        let box = OneShotContinuation<[USPlateReading]>()
        // Last-resort watchdog: even if a future SDK revision forgets to call back,
        // the UI must not stay on "Recognizing…" indefinitely.
        let watchdog = Task.detached(priority: .utility) {
            try? await Task.sleep(nanoseconds: 30_000_000_000)
            box.finish(.failure(LicensePlateError.invalidInput("US recognition timed out")))
        }
        defer { watchdog.cancel() }

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                box.install(continuation)
                // SDK calls back on its private serial queue; `box` makes the
                // callback/cancellation race safe and resumes exactly once.
                self.sdk.processPixelBuffer(buffer, useCenterCrop: useCenterCrop) { results, error in
                    if let error {
                        box.finish(.failure(error))
                        return
                    }
                    // Crop each reported plate box out of the input frame so the
                    // history list can show the real plate instead of a placeholder.
                    // The SDK box is in pixel coordinates with a top-left origin;
                    // CIImage uses a bottom-left origin, so flip Y when cropping.
                    let ciImage = CIImage(cvPixelBuffer: buffer)
                    let bufferSize = CGSize(width: CVPixelBufferGetWidth(buffer),
                                            height: CVPixelBufferGetHeight(buffer))
                    let readings: [USPlateReading] = (results ?? []).map { result -> USPlateReading in
                        let box = result.boundingBox
                        var plateCG: CGImage?
                        if box.width > 4, box.height > 4,
                           box.minX >= 0, box.minY >= 0,
                           box.maxX <= bufferSize.width, box.maxY <= bufferSize.height {
                            let ciRect = CGRect(x: box.minX,
                                                y: bufferSize.height - box.maxY,
                                                width: box.width,
                                                height: box.height)
                            let cropped = ciImage.cropped(to: ciRect)
                            plateCG = self.context.createCGImage(cropped, from: ciRect)
                        }
                        return USPlateReading(text: result.text,
                                              confidence: result.confidence,
                                              boundingBox: box,
                                              plateImage: plateCG)
                    }
                    box.finish(.success(readings))
                }
            }
        } onCancel: {
            box.finish(.failure(CancellationError()))
        }
    }
}
#else
/// Build-time fallback so adding the region switch never breaks the German build.
final class USPlateSDKUnavailableBridge: USPlateSDKBridging {
    func recognize(_ buffer: CVPixelBuffer, useCenterCrop: Bool) async throws -> [USPlateReading] {
        throw LicensePlateError.invalidInput(
            "US OCRSDK is not linked. Run `pod install` in the OCR directory to build "
            + "the local OCRSDK pod (init + processPixelBuffer:completion:).")
    }
}
#endif

enum USPlateSDKBridgeFactory {
    static func makeBridge() -> any USPlateSDKBridging {
        #if canImport(OCRSDK)
        return USPlateSDKBridge()
        #else
        return USPlateSDKUnavailableBridge()
        #endif
    }
}

/// Makes a buffer upright before handing it to the US SDK. The US SDK does not accept
/// an orientation parameter and assumes the incoming pixels are display-oriented.
private enum USFrameUprighter {
    static func upright(_ buffer: CVPixelBuffer,
                        orientation: CGImagePropertyOrientation,
                        context: CIContext) throws -> CVPixelBuffer {
        guard orientation != .up else { return buffer }
        let image = CIImage(cvPixelBuffer: buffer).oriented(orientation)
        guard let cgImage = context.createCGImage(image, from: image.extent) else {
            throw LicensePlateError.invalidInput("Could not rotate the input frame for the US SDK")
        }
        return try PlatePixelBufferFactory.makeBuffer(from: cgImage, format: .bgra)
    }
}

/// US equivalent of `LicensePlateRecognizer.recognizeVideoSamples`: decodes a finite
/// number of evenly spaced frames and bakes `preferredTransform` into the pixels.
enum USVideoFrameSampler {
    struct Frame {
        let buffer: CVPixelBuffer
        let size: CGSize
        let time: Double
    }

    static func sample(url: URL,
                       maxSamples: Int,
                       progress: (@Sendable (Double) -> Void)?) async throws -> [Frame] {
        guard maxSamples > 0 else { return [] }
        return try await Task.detached(priority: .utility) { () throws -> [Frame] in
            let asset = AVURLAsset(url: url)
            guard let track = asset.tracks(withMediaType: .video).first else {
                throw LicensePlateError.invalidInput("The selected video has no video track")
            }
            let transform = track.preferredTransform
            let natural = track.naturalSize
            let width = abs(transform.a) * natural.width + abs(transform.c) * natural.height
            let height = abs(transform.b) * natural.width + abs(transform.d) * natural.height
            guard width > 0, height > 0 else {
                throw LicensePlateError.invalidInput("The selected video has an invalid size")
            }

            let reader = try AVAssetReader(asset: asset)
            let output = AVAssetReaderTrackOutput(
                track: track,
                outputSettings: [String(kCVPixelBufferPixelFormatTypeKey): kCVPixelFormatType_32BGRA])
            output.alwaysCopiesSampleData = false
            guard reader.canAdd(output) else {
                throw LicensePlateError.invalidInput("Could not attach a frame reader to the video")
            }
            reader.add(output)
            guard reader.startReading() else {
                throw LicensePlateError.invalidInput("Could not start reading the video")
            }

            let duration = CMTimeGetSeconds(asset.duration)
            let estimatedFrames = max(1, Int(duration * 30))
            let step = max(1, estimatedFrames / maxSamples)
            let context = CIContext(options: nil)
            var frames: [Frame] = []
            var index = 0

            while frames.count < maxSamples, let sample = output.copyNextSampleBuffer() {
                defer { index += 1 }
                guard index % step == 0,
                      let pixel = CMSampleBufferGetImageBuffer(sample) else { continue }
                let ciImage = CIImage(cvPixelBuffer: pixel).transformed(by: transform)
                guard let cgImage = context.createCGImage(ciImage, from: ciImage.extent) else { continue }
                let buffer = try PlatePixelBufferFactory.makeBuffer(from: cgImage, format: .bgra)
                frames.append(Frame(buffer: buffer,
                                    size: CGSize(width: width, height: height),
                                    time: CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample))))
                progress?(min(1.0, Double(frames.count) / Double(maxSamples)))
            }

            if reader.status == .failed, frames.isEmpty, let failure = reader.error {
                throw failure
            }
            return frames
        }.value
    }
}

/// Cross-frame voter for the US engine, living in the adapter so the German SDK and
/// its `PlateVoteAggregator` stay untouched.
///
/// Why this is needed: `PlateVoteAggregator` was written for German plates. It counts
/// votes by the FULL `PlateResult.text` string and decides "same plate" via
/// `GermanPlateValidator.cityCode(in:)`. A US reading is `"California 8G0R834"` — the
/// state name and the plate share one string, and neither is a German city code. So a
/// one-glyph wobble in EITHER half produces a brand-new key, the correct and mistaken
/// variants never merge, votes split, and the final listed row can be a reading that
/// was seen once while the correct one was seen three times under three different
/// spellings. This is the "correct answer appears during recognition but the final
/// result is wrong / no result at all" symptom.
///
/// The camera path also only asks the SDK for one inference per frame (`sampleCount=1`),
/// so this layer is the only place cross-frame correction can happen. It accumulates a
/// short sliding window and emits, per physical plate, the most-voted state and the
/// most-voted plate number after position-aware glyph folding. The downstream generic
/// aggregator then sees a stable string and works as designed for both regions.
private final class USPlateFrameVoter: @unchecked Sendable {
    private struct Sample {
        let text: String
        let confidence: Float
        let boundingBox: CGRect
        let plateImage: CGImage?
        let time: Date
    }

    private var samples: [Sample] = []
    private let lock = NSLock()
    /// ~10 frames at the camera's ~0.55 s cadence: long enough to outvote a single
    /// bad OCR frame, short enough that a departing car does not linger.
    private static let window: TimeInterval = 6.0

    func reset() {
        lock.lock(); defer { lock.unlock() }
        samples.removeAll()
    }

    /// Folds a US reading into a canonical signature. `text` is `"STATE PLATE"`;
    /// the state is looked up against a fixed list (never a German city code), and the
    /// plate number uses US confusable pairs. The two halves are folded independently
    /// so a state wobble cannot corrupt the plate and vice versa.
    private static func signature(_ text: String) -> (state: String, plate: String)? {
        // Split on the LAST space: multi-word states ("New York ABC1234") must keep
        // their full name, and only the trailing token is the plate number.
        guard let split = text.lastIndex(of: " ") else { return nil }
        let state = String(text[text.startIndex..<split]).uppercased()
        let plate = foldPlate(String(text[text.index(after: split)...]).uppercased())
        guard !state.isEmpty, !plate.isEmpty else { return nil }
        return (state, plate)
    }

    /// Digit/letter pairs PaddleOCR confuses on US plates. Same spirit as the German
    /// position-aware folding, but applied to the whole alphanumeric number (US plates
    /// have no district/code split).
    /// Last line of defence for one-off garbage: dealer-frame text (phone numbers,
    /// ".com" URLs) sometimes survives OCR as a clean-looking token. A US plate is
    /// 3-8 alphanumeric characters; a longer string or a 7+ digit run is not one.
    private static func isPlausiblePlate(_ plate: String) -> Bool {
        let count = plate.count
        if count < 3 || count > 8 { return false }
        if count >= 7 && plate.allSatisfy({ $0.isNumber }) { return false }
        return true
    }

    private static func foldPlate(_ plate: String) -> String {
        String(plate.map { ch in
            switch ch {
            case "O", "Q", "D": return "0"
            case "I", "L": return "1"
            case "Z": return "2"
            case "A": return "4"
            case "S": return "5"
            case "G": return "6"
            case "T": return "7"
            case "B": return "8"
            default: return ch
            }
        })
    }

    /// Groups samples into physical plates by bounding-box overlap first (cheap and
    /// robust while the phone is still), falling back to a near-identical folded
    /// signature. Then picks the most-voted exact state and plate within each group.
    func vote(_ readings: [USPlateReading], now: Date = Date()) -> [USPlateReading] {
        lock.lock(); defer { lock.unlock() }
        samples.removeAll { now.timeIntervalSince($0.time) > Self.window }
        // Remember which samples are from THIS frame. Only those get emitted: a
        // plate that left the frame must not keep being reported from old votes.
        let currentStart = samples.count
        for reading in readings {
            guard let sig = Self.signature(reading.text),
                  Self.isPlausiblePlate(sig.plate) else { continue }
            samples.append(Sample(text: reading.text,
                                  confidence: reading.confidence,
                                  boundingBox: reading.boundingBox,
                                  plateImage: reading.plateImage,
                                  time: now))
        }
        guard !samples.isEmpty else { return [] }

        // Union-find style grouping: a sample joins a group when its box overlaps the
        // group's box or its folded signature is within one edit of a member's.
        struct Group {
            var members: [Int] = []
            var box: CGRect
        }
        var groups: [Group] = []
        for (index, sample) in samples.enumerated() {
            guard let sig = Self.signature(sample.text) else { continue }
            var target: Int?
            for g in groups.indices {
                let overlap = Self.iou(sample.boundingBox, groups[g].box)
                let near = groups[g].members.contains { memberIndex in
                    guard let memberSig = Self.signature(samples[memberIndex].text) else { return false }
                    return memberSig.state == sig.state
                        && Self.levenshtein(memberSig.plate, sig.plate) <= 1
                }
                if overlap >= 0.3 || near { target = g; break }
            }
            if let g = target {
                groups[g].members.append(index)
                groups[g].box = Self.smooth(groups[g].box, sample.boundingBox)
            } else {
                groups.append(Group(members: [index], box: sample.boundingBox))
            }
        }

        var output: [USPlateReading] = []
        for group in groups {
            // Only emit groups that have at least one reading in the current frame.
            guard group.members.contains(where: { $0 >= currentStart }) else { continue }
            var stateVotes: [String: Int] = [:]
            var plateVotes: [String: Int] = [:]
            var bestByText: [String: Sample] = [:]
            for index in group.members {
                let sample = samples[index]
                guard let sig = Self.signature(sample.text) else { continue }
                stateVotes[sig.state, default: 0] += 1
                plateVotes[sig.plate, default: 0] += 1
                if bestByText[sample.text].map({ sample.confidence > $0.confidence }) ?? true {
                    bestByText[sample.text] = sample
                }
            }
            guard let state = stateVotes.max(by: { $0.value < $1.value })?.key,
                  let plate = plateVotes.max(by: { $0.value < $1.value })?.key else { continue }
            // Keep the exact text/spelling of the highest-confidence frame for the
            // folded winner so the displayed number comes from a real reading.
            let representative = bestByText.values
                .filter { sample in
                    guard let sig = Self.signature(sample.text) else { return false }
                    return sig.state == state && sig.plate == plate
                }
                .max { $0.confidence < $1.confidence }
            guard let rep = representative else { continue }
            // Text/confidence come from the winning frame, but geometry comes from
            // the group's cross-frame smoothed box: a single frame's OCR text quad
            // can be clipped or shifted, while the accumulated box is stable. The
            // downstream CameraController smooths again, so start from a clean one.
            output.append(USPlateReading(text: rep.text,
                                         confidence: rep.confidence,
                                         boundingBox: group.box,
                                         plateImage: rep.plateImage))
        }
        return output
    }

    /// Offline batch vote for a finite set of readings — the several views of a
    /// still photo, or every sampled frame of a video. Unlike `vote`, there is no
    /// wall-clock window and no "only emit groups seen in the current frame" rule:
    /// every group is a candidate. State and number are tallied independently
    /// after US glyph folding, so a one-glyph wobble cannot split the tally the
    /// way the German `PlateVoteAggregator` (full-text key) does.
    static func consolidate(_ readings: [USPlateReading],
                            minimumVotes: Int = 1,
                            limit: Int? = nil) -> [USPlateReading] {
        struct Group {
            var members: [Int] = []
            var box: CGRect
        }
        var groups: [Group] = []
        for (index, sample) in readings.enumerated() {
            guard let sig = signature(sample.text), isPlausiblePlate(sig.plate) else { continue }
            var target: Int?
            for g in groups.indices {
                let overlap = iou(sample.boundingBox, groups[g].box)
                var near = false
                for memberIndex in groups[g].members {
                    guard let memberSig = signature(readings[memberIndex].text) else { continue }
                    if memberSig.state == sig.state,
                       levenshtein(memberSig.plate, sig.plate) <= 1 {
                        near = true
                        break
                    }
                }
                if overlap >= 0.3 || near { target = g; break }
            }
            if let g = target {
                groups[g].members.append(index)
                groups[g].box = smooth(groups[g].box, sample.boundingBox)
            } else {
                groups.append(Group(members: [index], box: sample.boundingBox))
            }
        }

        struct Winner {
            let reading: USPlateReading
            let votes: Int
            let box: CGRect
            let quality: Int
        }
        var winners: [Winner] = []
        for group in groups {
            var stateTally: [String: Int] = [:]
            var plateTally: [String: Int] = [:]
            var bestByText: [String: USPlateReading] = [:]
            for index in group.members {
                let sample = readings[index]
                guard let sig = signature(sample.text) else { continue }
                let weight = 1 + max(0, quality(sig.plate) / 100)
                stateTally[sig.state, default: 0] += weight
                plateTally[sig.plate, default: 0] += weight
                if bestByText[sample.text].map({ sample.confidence > $0.confidence }) ?? true {
                    bestByText[sample.text] = sample
                }
            }
            guard let state = bestKey(stateTally), let plate = bestKey(plateTally) else { continue }
            let representative = bestByText.values
                .filter { sample in
                    guard let sig = signature(sample.text) else { return false }
                    return sig.state == state && sig.plate == plate
                }
                .max { $0.confidence < $1.confidence }
            guard let rep = representative else { continue }
            winners.append(Winner(reading: rep,
                                  votes: group.members.count,
                                  box: group.box,
                                  quality: quality(plate)))
        }
        winners.sort { a, b in
            if a.votes != b.votes { return a.votes > b.votes }
            if a.quality != b.quality { return a.quality > b.quality }
            return a.reading.confidence > b.reading.confidence
        }
        let filtered = winners.filter { $0.votes >= minimumVotes }
        let limited = limit.map { Array(filtered.prefix($0)) } ?? filtered
        return limited.map { winner in
            USPlateReading(text: winner.reading.text,
                           confidence: winner.reading.confidence,
                           boundingBox: winner.box,
                           plateImage: winner.reading.plateImage)
        }
    }

    /// Deterministic argmax: highest tally, then highest text quality, then lexical.
    private static func bestKey(_ tally: [String: Int]) -> String? {
        tally.max { a, b in
            if a.value != b.value { return a.value < b.value }
            let qa = quality(a.key), qb = quality(b.key)
            if qa != qb { return qa < qb }
            return a.key < b.key
        }?.key
    }

    /// Mirrors the C++ `USPlateTextScore`: a canonical US plate number is 5-8
    /// mixed alphanumeric characters. Used only to weight votes and break ties,
    /// never to reject a reading (`isPlausiblePlate` is the gate for that).
    private static func quality(_ plate: String) -> Int {
        let cleaned = plate.uppercased().filter { $0.isLetter || $0.isNumber }
        let len = cleaned.count
        var score = 0
        if len >= 5 && len <= 8 { score += 100 }
        else if len >= 3 { score += 20 }
        else { score -= 100 }
        let digits = cleaned.filter { $0.isNumber }.count
        if digits > 0 && digits < len { score += 60 }
        return score
    }

    private static func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let intersection = a.intersection(b)
        guard !intersection.isNull, intersection.width > 0, intersection.height > 0 else { return 0 }
        let area = intersection.width * intersection.height
        let union = a.width * a.height + b.width * b.height - area
        return union > 0 ? area / union : 0
    }

    private static func smooth(_ a: CGRect, _ b: CGRect) -> CGRect {
        CGRect(x: a.minX + (b.minX - a.minX) * 0.5,
               y: a.minY + (b.minY - a.minY) * 0.5,
               width: a.width + (b.width - a.width) * 0.5,
               height: a.height + (b.height - a.height) * 0.5)
    }

    private static func levenshtein(_ a: String, _ b: String) -> Int {
        let x = Array(a), y = Array(b)
        if x.isEmpty { return y.count }
        if y.isEmpty { return x.count }
        var previous = Array(0...y.count)
        for i in x.indices {
            var current = [i + 1]
            for j in y.indices {
                let cost = x[i] == y[j] ? 0 : 1
                current.append(min(current[j] + 1, previous[j + 1] + 1, previous[j] + cost))
            }
            previous = current
        }
        return previous[y.count]
    }
}

/// Adapter that exposes the US SDK through the same protocol the camera controller and
/// the image/video passes already use. All US results are converted to `PlateResult`,
/// whose bounding box is normalized so the existing overlays keep working unchanged.
final class USPlateRecognitionService: LicensePlateRecognizing, @unchecked Sendable {
    /// Shown in the same diagnostic slot as the German detector identity.
    static let detectorInfo = "US OCRSDK · PaddleLite det/cls/rec"

    private let bridge: any USPlateSDKBridging
    private let context = CIContext(options: nil)
    /// Live-camera cross-frame voter. Stills and video use their own dedup paths, so
    /// only frames arriving with a detections callback (the camera funnel) vote here.
    private let frameVoter = USPlateFrameVoter()

    init(bridge: any USPlateSDKBridging = USPlateSDKBridgeFactory.makeBridge()) {
        self.bridge = bridge
    }

    /// Drops any accumulated frames — call when switching region or starting a new
    /// capture session so a car seen before the switch cannot vote into the new one.
    func resetVoting() { frameVoter.reset() }

    func recognizeFrame(_ pixelBuffer: CVPixelBuffer,
                        orientation: CGImagePropertyOrientation,
                        mode: RecognitionMode,
                        tiled: Bool,
                        onDetections: (@Sendable ([PlateDetection], CGSize) -> Void)?) async throws -> PlateFrameResult {
        let buffer = try USFrameUprighter.upright(pixelBuffer, orientation: orientation, context: context)
        // Camera frames arrive in portrait orientation; the original US demo's
        // purple crop box only exists on the live camera preview. Stills and
        // video frames are already full-frame images, so leave them uncropped.
        var readings = try await bridge.recognize(buffer,
                                                  useCenterCrop: orientation == .right)
        // `onDetections != nil` is the camera funnel's signature. Only there do we
        // need cross-frame correction: the SDK reads one frame at a time and the
        // generic aggregator cannot merge US state+plate strings on its own.
        if onDetections != nil {
            readings = frameVoter.vote(readings)
        }
        let width = CGFloat(CVPixelBufferGetWidth(buffer))
        let height = CGFloat(CVPixelBufferGetHeight(buffer))
        guard width > 0, height > 0 else {
            throw LicensePlateError.invalidInput("The US SDK received an empty frame")
        }
        let size = CGSize(width: width, height: height)
        let plates = readings.map { reading -> PlateResult in
            // The C++ recognizer may emit NaN/inf for a degenerate crop. Clamp at the
            // boundary so UI formatting (`Int(confidence * 100)`) can never trap.
            let rawConfidence: Float = reading.confidence
            let confidence: Float = rawConfidence.isFinite
                ? min(Float(1), max(Float(0), rawConfidence))
                : Float(0)
            return PlateResult(text: reading.text,
                               confidence: confidence,
                               boundingBox: CGRect(x: reading.boundingBox.minX / width,
                                                   y: reading.boundingBox.minY / height,
                                                   width: reading.boundingBox.width / width,
                                                   height: reading.boundingBox.height / height),
                               imageSize: size,
                               candidates: [],
                               correctedPlateImage: reading.plateImage)
        }
        // The US SDK does not expose raw detections; report none so the diagnostics
        // panel stays honest about where each result came from.
        onDetections?([], size)
        return PlateFrameResult(detections: [], plates: plates, imageSize: size)
    }

    /// Photos: a still has no temporal frames to vote on, so reproduce the live
    /// camera's two accuracy ingredients synthetically — run the SDK over two
    /// independent views of the same image, then batch-vote their readings with
    /// the same US-aware voter the camera uses.
    ///
    /// View 1 is the whole frame (tiled YOLO, the plate can be anywhere). View 2
    /// is the demo's centre 2:1 strip — the exact input distribution the US YOLO
    /// verifier was trained on and the main reason live recognition is accurate.
    /// The SDK maps both views' boxes back into full-frame coordinates, so they
    /// share one coordinate space and can be voted together with no remapping.
    func recognizeStill(_ buffer: CVPixelBuffer) async throws -> PlateFrameResult {
        let width = CGFloat(CVPixelBufferGetWidth(buffer))
        let height = CGFloat(CVPixelBufferGetHeight(buffer))
        guard width > 0, height > 0 else {
            throw LicensePlateError.invalidInput("The US SDK received an empty frame")
        }
        let size = CGSize(width: width, height: height)

        // The whole-frame view is mandatory: a plate off-centre is invisible to
        // the 2:1 strip. The strip is a best-effort second opinion (its callback
        // may fail while the first view still produced a usable reading).
        var readings = try await bridge.recognize(buffer, useCenterCrop: false)
        let stripReadings = (try? await bridge.recognize(buffer, useCenterCrop: true)) ?? []
        readings.append(contentsOf: stripReadings)

        // Both views observe the SAME still, and the US pipeline emits a single
        // plate per view. Converge on the strongest group: a 5-8 char mixed
        // reading outranks a stray long/all-letter frame-text read, so the
        // "correct reading appeared, final answer is wrong" case is resolved.
        let winners = USPlateFrameVoter.consolidate(readings, limit: 1)
        return PlateFrameResult(detections: [],
                                plates: Self.makePlateResults(winners, size: size),
                                imageSize: size)
    }

    /// One sampled video frame. The live camera is accurate because it feeds the
    /// US YOLO verifier a 2:1 centre strip — its training distribution. Extracted
    /// video frames used the whole frame instead, where the tiled verifier emits
    /// out-of-distribution hits (bumper bands) and misses small plates.
    ///
    /// Run BOTH views and return all their readings. A recorded clip has no
    /// user-aimed centre box, so the plate may sit anywhere: short-circuiting on
    /// the strip would let one bumper-band misread permanently hide the real
    /// plate. The whole-frame view (5 scale variants) stays the primary one; the
    /// strip is a cheap second opinion (1 sample, ~20% extra cost). Cross-frame
    /// correction is deliberately NOT applied here — `consolidateVideo` votes
    /// over the whole clip in one batch, which is what a finite offline pass needs.
    func recognizeVideoFrame(_ buffer: CVPixelBuffer) async throws -> PlateFrameResult {
        let width = CGFloat(CVPixelBufferGetWidth(buffer))
        let height = CGFloat(CVPixelBufferGetHeight(buffer))
        guard width > 0, height > 0 else {
            throw LicensePlateError.invalidInput("The US SDK received an empty frame")
        }
        let size = CGSize(width: width, height: height)

        var readings = try await bridge.recognize(buffer, useCenterCrop: false)
        let stripReadings = (try? await bridge.recognize(buffer, useCenterCrop: true)) ?? []
        readings.append(contentsOf: stripReadings)
        return PlateFrameResult(detections: [],
                                plates: Self.makePlateResults(readings, size: size),
                                imageSize: size)
    }

    /// Converts SDK pixel-space readings into normalized `PlateResult`s, clamping
    /// a degenerate crop's NaN/inf confidence so UI formatting can never trap.
    private static func makePlateResults(_ readings: [USPlateReading],
                                         size: CGSize) -> [PlateResult] {
        guard size.width > 0, size.height > 0 else { return [] }
        return readings.map { reading -> PlateResult in
            let raw = reading.confidence
            let confidence: Float = raw.isFinite ? min(Float(1), max(Float(0), raw)) : Float(0)
            let box = reading.boundingBox
            return PlateResult(text: reading.text,
                               confidence: confidence,
                               boundingBox: CGRect(x: box.minX / size.width,
                                                   y: box.minY / size.height,
                                                   width: box.width / size.width,
                                                   height: box.height / size.height),
                               imageSize: size,
                               candidates: [],
                               correctedPlateImage: reading.plateImage)
        }
    }

    /// US-only video aggregation, replacing `PlateVoteAggregator.consolidateVideo`.
    ///
    /// The German aggregator keys votes on the FULL text string, links "same car"
    /// through `GermanPlateValidator.cityCode`, and drops any group with fewer
    /// than `minimumFrames=2` sightings unless confidence >= 0.85. A US confidence
    /// is a STATE-CLASSIFIER score (commonly 0.3-0.6), so that gate silently threw
    /// away correct single sightings — the "many detections, no result" symptom —
    /// while a one-glyph wobble in `"California 8G0R834"` opened a new track and
    /// split the vote. State and number are tallied independently after US glyph
    /// folding here, exactly like the verified live-camera voter.
    static func consolidateVideo(_ samples: [PlateVideoSample]) -> [PlateResult] {
        var readings: [USPlateReading] = []
        var size = CGSize.zero
        for sample in samples {
            let w = sample.imageSize.width
            let h = sample.imageSize.height
            guard w > 0, h > 0 else { continue }
            if size.width == 0 { size = sample.imageSize }
            for plate in sample.plates {
                let b = plate.boundingBox
                readings.append(USPlateReading(
                    text: plate.text,
                    confidence: plate.confidence,
                    boundingBox: CGRect(x: b.minX * w, y: b.minY * h,
                                        width: b.width * w, height: b.height * h),
                    plateImage: plate.correctedPlateImage))
            }
        }
        guard !readings.isEmpty, size.width > 0, size.height > 0 else { return [] }

        // A lone one-frame sighting is usually a misread, so prefer groups seen at
        // least twice. But never return an empty list when the clip DID produce
        // readings — that was the "many detections, no result" complaint, caused
        // by the German aggregator's minimumFrames / 0.85-confidence gate.
        var winners = USPlateFrameVoter.consolidate(readings, minimumVotes: 2)
        if winners.isEmpty {
            winners = USPlateFrameVoter.consolidate(readings, minimumVotes: 1)
        }
        return winners.map { reading -> PlateResult in
            let raw = reading.confidence
            let confidence: Float = raw.isFinite ? min(Float(1), max(Float(0), raw)) : Float(0)
            let box = reading.boundingBox
            return PlateResult(text: reading.text,
                               confidence: confidence,
                               boundingBox: CGRect(x: box.minX / size.width,
                                                   y: box.minY / size.height,
                                                   width: box.width / size.width,
                                                   height: box.height / size.height),
                               imageSize: size,
                               candidates: [],
                               correctedPlateImage: reading.plateImage)
        }
    }

    func recognize(in buffer: CVPixelBuffer,
                   orientation: CGImagePropertyOrientation,
                   mode: RecognitionMode,
                   tiled: Bool) async throws -> PlateFrameResult {
        try await recognizeFrame(buffer, orientation: orientation, mode: mode,
                                 tiled: tiled, onDetections: nil)
    }

    func recognizeVideo(at url: URL,
                        mode: RecognitionMode,
                        maxSamples: Int,
                        progress: (@Sendable (Double) -> Void)?) async throws -> [PlateResult] {
        let frames = try await USVideoFrameSampler.sample(url: url,
                                                           maxSamples: maxSamples,
                                                           progress: progress)
        var samples: [PlateVideoSample] = []
        for (index, frame) in frames.enumerated() {
            try Task.checkCancellation()
            let result = try await recognizeFrame(frame.buffer, orientation: .up,
                                                  mode: mode, tiled: false, onDetections: nil)
            samples.append(PlateVideoSample(id: index,
                                            time: frame.time,
                                            imageSize: frame.size,
                                            detections: result.detections,
                                            plates: result.plates))
        }
        // Dedup by exact text used to keep ONE frame per spelling and then show
        // every spelling — a wobble produced several rows for the same car. Route
        // all sampled frames through the US vote instead.
        return Self.consolidateVideo(samples)
    }
}
