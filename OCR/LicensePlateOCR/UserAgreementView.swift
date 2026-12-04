import SwiftUI

/// First-launch user agreement sheet. SwiftUI `.sheet` presents from the bottom
/// edge — the slide-up dialog shown on first use. Acceptance is persisted in
/// UserDefaults (`hasAcceptedUserAgreement`, see ContentView), so the sheet
/// appears once per install and never again.
///
/// `interactiveDismissDisabled` blocks the swipe-down gesture: the user must
/// explicitly Agree. Decline keeps the sheet up and explains why acceptance is
/// required (no programmatic exit — Apple rejects `exit(0)` calls).
struct UserAgreementView: View {
    /// Called when the user accepts; the presenter closes the sheet.
    var onAccept: () -> Void

    @State private var showDeclineAlert = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        self.section(
                            "1. Local Processing Only",
                            "All license-plate recognition runs entirely on this device. The detection and text-recognition models execute locally; no image ever leaves your phone."
                        )
                        self.section(
                            "2. No Data Collection",
                            "This app does not collect, upload, share or sell any personal data. Camera frames, photos, videos and recognition results are never transmitted. There are no analytics, no tracking and no advertising."
                        )
                        self.section(
                            "3. Camera & User Content",
                            "The camera is used solely for live recognition. Frames are processed in memory and discarded — nothing is saved unless you explicitly export a result. Photos and videos you select are read locally for recognition only."
                        )
                        self.section(
                            "4. Acceptable Use",
                            "Use this app only for purposes permitted by applicable law. You are responsible for complying with local privacy and data-protection regulations when scanning vehicles or license plates."
                        )
                        self.section(
                            "5. Changes to These Terms",
                            "These terms may be updated with app releases. Continued use of the app after an update constitutes acceptance of the revised terms."
                        )
                    }
                    .padding()
                }

                Divider()

                VStack(spacing: 12) {
                    Button {
                        self.onAccept()
                    } label: {
                        Text("Agree & Continue")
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
            .navigationTitle("Terms of Use & Privacy")
            .navigationBarTitleDisplayMode(.inline)
        }
        .interactiveDismissDisabled()
        .alert("Agreement Required", isPresented: $self.showDeclineAlert) {
            Button("OK", role: .cancel) {}
        } message: {
            Text("You must accept the Terms of Use to use this app. All recognition is processed locally on your device — no data is collected or uploaded.")
        }
    }

    private func section(_ title: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.headline)
            Text(text)
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
    }
}
