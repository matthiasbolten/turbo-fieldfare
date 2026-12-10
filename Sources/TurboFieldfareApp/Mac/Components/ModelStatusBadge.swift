import TurboFieldfareAppCore
import SwiftUI
import TurboFieldfareMacPresentation

struct ModelStatusBadge: View {
    let model: AppModel

    var body: some View {
        HStack(spacing: 6) {
            statusDot
            ModelPickerMenu(model: model)
                .accessibilityIdentifier(.hudStatus)
        }
    }

    @ViewBuilder
    private var statusDot: some View {
        switch model.presentation.severity {
        case .neutral: dot(.gray)
        case .active, .warning: dot(.orange)
        case .success: dot(.green)
        case .error: dot(.red)
        }
    }

    private func dot(_ color: Color) -> some View {
        Circle().fill(color).frame(width: 8, height: 8).accessibilityHidden(true)
    }
}

/// Toolbar model switcher. Lists every supported model with its install
/// state; choosing one unloads the current model and shows the new model's
/// install or load controls.
struct ModelPickerMenu: View {
    let model: AppModel

    var body: some View {
        Menu {
            ForEach(model.availableModels) { descriptor in
                Button {
                    Task { await model.selectModel(descriptor) }
                } label: {
                    if descriptor.id == model.installDescriptor.id {
                        Label(itemTitle(descriptor), systemImage: "checkmark")
                    } else {
                        Text(itemTitle(descriptor))
                    }
                }
            }
        } label: {
            Text(model.installDescriptor.displayName)
                .font(.callout.weight(.semibold))
                .lineLimit(1)
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(model.canChangeModel ? .visible : .hidden)
        .fixedSize()
        .disabled(!model.canChangeModel)
        .help(helpText)
        .accessibilityLabel("Model")
        .accessibilityValue(model.installDescriptor.displayName)
    }

    private func itemTitle(_ descriptor: AppModelInstallDescriptor) -> String {
        model.isModelInstalled(descriptor)
            ? descriptor.displayName
            : "\(descriptor.displayName) (not installed)"
    }

    private var helpText: String {
        guard model.canChangeModel else {
            return "Finish the current generation, model load, or download to switch models."
        }
        return "\(model.installDescriptor.repoID). Click to switch models."
    }
}

/// The same choice for the main menu (Model > Select Model).
struct ModelSelectionCommands: View {
    let model: AppModel

    var body: some View {
        Picker("Select Model", selection: selection) {
            ForEach(model.availableModels) { descriptor in
                Text(model.isModelInstalled(descriptor)
                     ? descriptor.displayName
                     : "\(descriptor.displayName) (not installed)")
                    .tag(descriptor.id)
            }
        }
        .disabled(!model.canChangeModel)
    }

    private var selection: Binding<String> {
        Binding(
            get: { model.installDescriptor.id },
            set: { id in
                guard let descriptor = model.availableModels.first(where: { $0.id == id })
                else { return }
                Task { await model.selectModel(descriptor) }
            })
    }
}
