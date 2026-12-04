import SwiftUI
import PDFKit

/// First-launch Privacy Policy sheet, matching the original ITL-ALPR app:
/// titled "Privacy Policy" and rendering the CONTENT of the official policy
/// PDF (hosted on alpr-sdk.itlogica.net) inline via PDFKit, with Agree /
/// Decline actions pinned at the bottom. Acceptance persists via `@AppStorage`
/// (`hasAcceptedUserAgreement` in ContentView) so it shows once per install.
///
/// `interactiveDismissDisabled` blocks the swipe-down gesture: the user must
/// explicitly Agree. Decline keeps the sheet up and explains why acceptance is
/// required (no programmatic exit — Apple rejects `exit(0)` calls).
struct UserAgreementView: View {
    /// The official privacy-policy document, served from the marketing site
    /// (alpr-sdk.itlogica.net — verified reachable, HTTP 200).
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
                // The policy PDF rendered inline — the user reads the actual
                // document, not just a link to it.
                if let document {
                    PDFKitView(document: document)
                } else if loadFailed {
                    // Offline / unreachable: fall back to a readable message
                    // plus the raw URL so acceptance is still informed.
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
