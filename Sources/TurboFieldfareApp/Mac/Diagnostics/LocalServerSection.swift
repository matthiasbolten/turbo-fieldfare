import AppKit
import SwiftUI
import TurboFieldfareAppCore
import TurboFieldfareMacPresentation

/// Switches the OpenAI-compatible server on and says where it answers.
struct LocalServerSection: View {
    let model: AppModel
    @StoredState private var portText = ""
    @FocusState private var portIsFocused: Bool

    var body: some View {
        Section("Local Server") {
            Toggle("Local server", isOn: Binding(
                get: { model.serverSettings.isEnabled },
                set: { enabled in
                    commitPort()
                    model.setServerEnabled(enabled)
                }))
                .toggleStyle(.switch)
                .accessibilityIdentifier(.inspectorServer)
            LabeledContent("Port") {
                TextField("Port", text: $portText)
                    .labelsHidden()
                    .multilineTextAlignment(.trailing)
                    .monospacedDigit()
                    .frame(width: 72)
                    .focused($portIsFocused)
                    .onSubmit(commitPort)
                    .onChange(of: portIsFocused) { _, focused in
                        if !focused { commitPort() }
                    }
                    .accessibilityIdentifier(.inspectorServerPort)
            }
            .disabled(!model.canEditServerSettings)
            LabeledContent("Queue") {
                Stepper(value: Binding(
                    get: { model.serverSettings.queueLimit },
                    set: { model.setServerQueueLimit($0) }),
                    in: AppServerSettings.allowedQueueLimits) {
                    Text("\(model.serverSettings.queueLimit)").monospacedDigit()
                }
                .fixedSize()
                .accessibilityIdentifier(.inspectorServerQueue)
            }
            .disabled(!model.canEditServerSettings)
            LabeledContent("State") {
                Text(stateText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            if let endpoint = model.serverState.endpoint {
                LabeledContent("URL") {
                    HStack(spacing: 6) {
                        Text(endpoint.baseURL)
                            .font(.caption.monospaced())
                            .textSelection(.enabled)
                        Button {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(endpoint.baseURL, forType: .string)
                        } label: {
                            Label("Copy server URL", systemImage: "doc.on.doc")
                                .labelStyle(.iconOnly)
                        }
                        .buttonStyle(.borderless)
                        .help("Copy server URL")
                        .accessibilityIdentifier(.inspectorServerCopyURL)
                    }
                }
                LabeledContent("Model name") {
                    Text(endpoint.modelID)
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                }
            }
            if case .failed(let reason) = model.serverState {
                Text(reason)
                    .font(.caption)
                    .foregroundStyle(.red)
                Button("Try Again", action: model.retryServer)
                    .accessibilityIdentifier(.inspectorServerRetry)
            }
            Text("Lets programs on this Mac use the loaded model through an "
                + "OpenAI-compatible API. It has no password. Chat and requests "
                + "slow each other down while both run. With too little memory for "
                + "both at once, your message waits for a request that is already "
                + "running, and the chat is read again after it.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .onAppear(perform: showPort)
    }

    private var stateText: String {
        model.serverState.endpoint == nil
            ? model.serverState.label
            : ServerPresentation.activityText(model.serverActivity)
    }

    private func showPort() { portText = String(model.serverSettings.port) }

    /// An unusable entry goes back to the port in force.
    private func commitPort() {
        if let port = Int(portText.trimmingCharacters(in: .whitespaces)) {
            model.setServerPort(port)
        }
        showPort()
    }
}
