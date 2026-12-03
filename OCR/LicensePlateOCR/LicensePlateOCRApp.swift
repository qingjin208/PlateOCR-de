/*
 License Plate OCR SDK — Demo App
 
 Abstract:
 App entry point. The recognition engine lives in `LicensePlateSDK` and is reusable;
 this app is just a thin demo that lets a user pick an image or a video, choose the
 `fast` / `accurate` mode, and see the detected German plates.
 */

import SwiftUI

@main
struct LicensePlateOCRApp: App {
    var body: some Scene {
        WindowGroup {
            // iPhone Duo moves a navigation container's bars (toolbar / tab bar) into
            // the vertical bar beside the status bar when built with the iOS 27.1 SDK.
            // Custom controls are ignored by that system behaviour, so wrap the root in
            // NavigationStack and attach the source/recognition controls as ToolbarItems
            // (see ContentView.duoToolbar). This is the only way to have them land
            // precisely under the clock / Wi-Fi / camera column on the outer display.
            NavigationStack {
                ContentView()
            }
        }
    }
}
