"""Run separately: real Qt smoke test, with no camera or real settings writes."""
import os
import sys
from pathlib import Path
from unittest.mock import patch, mock_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFontDatabase
import modules.globals as settings
import modules.ui as ui
from modules.quality import PRESETS

app = QApplication.instance() or QApplication([])
if sys.platform == 'win32':
    QFontDatabase.addApplicationFont(os.path.join(os.environ.get('WINDIR', 'C:/Windows'), 'Fonts/segoeui.ttf'))
app.setStyleSheet(ui.QSS)
with patch.object(ui, 'load_switch_states'), patch.object(ui, 'save_switch_states'), \
        patch.object(ui, 'get_available_cameras', return_value=([0], ['Test camera'])):
    window = ui.MainWindow(lambda: None, lambda: None)
    for name, expected in PRESETS.items():
        window.cb_quality_preset.setCurrentText(name)
        window._apply_quality_preset()
        assert settings.enhancement_strength == expected['enhancement_strength']
        assert settings.face_color_match_strength == expected['face_color_match_strength']
        assert settings.face_color_match and not settings.source_skin_tone
        assert window.cb_enhancer.currentText() == expected['enhancer']
    window.cb_quality_preset.setCurrentText('Natural')
    window._apply_quality_preset()
    window.show()
    app.processEvents()
    window._main_scroll.verticalScrollBar().setValue(450)
    app.processEvents()
    output = ROOT / '.tmp' / 'quality-ui.png'
    output.parent.mkdir(exist_ok=True)
    window.grab().save(str(output))
    window.close()

# Round-trip the actual serializer without changing the user's settings file.
writer = mock_open()
with patch('builtins.open', writer):
    ui.save_switch_states()
serialized = ''.join(call.args[0] for call in writer().write.call_args_list)
settings.enhancement_strength = 0
with patch('builtins.open', mock_open(read_data=serialized)):
    ui.load_switch_states()
assert settings.enhancement_strength == PRESETS['Natural']['enhancement_strength']
assert settings.face_color_match_strength == 0.8
print('Qt controls, all presets and settings round-trip passed; screenshot:', output)
