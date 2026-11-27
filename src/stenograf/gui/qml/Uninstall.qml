// Removing Stenograf: what goes, what stays, one button. The paths are
// selectable so a person can look before they click; the meetings are named
// under "Stays" because that is the question everyone has here.
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

Panel {
    id: page

    property var screen

    heading: "Remove Stenograf"
    hint: "Takes Stenograf off this computer. Your meetings stay where they are."
    cardWidth: 720
    busy: page.screen.state.busy

    Component.onCompleted: if (page.screen)
        page.screen.opened()

    component Entry: ColumnLayout {
        id: entry

        required property var modelData

        spacing: 1
        Layout.fillWidth: true

        Text {
            text: entry.modelData.label
            color: Theme.text
            font.pixelSize: Theme.textBody
            wrapMode: Text.WordWrap
            Layout.fillWidth: true
        }

        TextEdit {
            visible: entry.modelData.path.length > 0
            text: entry.modelData.path
            color: Theme.muted
            font.pixelSize: Theme.textSmall
            font.family: Theme.mono
            wrapMode: Text.WrapAnywhere
            readOnly: true
            selectByMouse: true
            selectionColor: Theme.accent
            selectedTextColor: Theme.accentText
            Layout.fillWidth: true
        }
    }

    SectionLabel {
        visible: page.screen.state.ready
        text: "Removed"
    }

    Repeater {
        model: page.screen.state.removed

        delegate: Entry {}
    }

    SectionLabel {
        visible: page.screen.state.ready
        text: "Stays"
        Layout.topMargin: 10
    }

    Repeater {
        model: page.screen.state.kept

        delegate: Entry {}
    }

    Text {
        visible: text.length > 0
        text: page.screen.state.manual
        color: Theme.text
        font.pixelSize: Theme.textBody
        wrapMode: Text.WordWrap
        Layout.fillWidth: true
        Layout.topMargin: 6
    }

    // Why it cannot go ahead (a meeting running, another Stenograf open), or
    // that it has.
    Text {
        visible: text.length > 0
        text: page.screen.state.text
        color: page.screen.state.busy ? Theme.text : Theme.bad
        font.pixelSize: Theme.textBody
        wrapMode: Text.WordWrap
        Layout.fillWidth: true
        Layout.topMargin: 6
    }

    actions: [
        Btn {
            text: "Remove Stenograf"
            glyph: "trash"
            primary: true
            enabled: page.screen.state.ready && !page.screen.state.busy
            Layout.fillWidth: true
            onClicked: page.screen.remove()
        },

        Btn {
            text: "Cancel"
            enabled: !page.screen.state.busy
            Layout.fillWidth: true
            onClicked: page.app.back()
        }
    ]
}
