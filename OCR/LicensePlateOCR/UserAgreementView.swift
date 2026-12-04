import SwiftUI

/// First-launch Privacy Policy sheet, matching the original ITL-ALPR app:
/// titled "Privacy Policy" with the official policy document URL (hosted on
/// itlogica.com, same PDF the marketing site links under Imprint and Legal)
/// as the content. Acceptance persists via `@AppStorage`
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

    var body: some View {
        NavigationStack {
            VStack(spacing: 20) {
                Spacer()

                Text("Privacy Policy")
                    .font(.title2.weight(.semibold))

                Text("All license-plate recognition in this app runs locally on your device — no data is collected or uploaded. Our full privacy policy is available at:")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 24)

                Link(destination: Self.policyURL) {
                    Text(Self.policyURL.absoluteString)
                        .font(.footnote)
                        .multilineTextAlignment(.center)
                }

                Spacer()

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
        }
        .interactiveDismissDisabled()
        .alert("Agreement Required", isPresented: $showDeclineAlert) {
            Button("OK", role: .cancel) {}
        } message: {
            Text("You must accept the Privacy Policy to use this app.")
        }
    }
}
