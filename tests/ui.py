from pathlib import Path
import sys
from streamlit.testing.v1 import AppTest
sys.path.insert(0,str(Path('src').resolve()))
app=AppTest.from_file(str(Path('src/demo_app_final.py').resolve()),default_timeout=100).run()
assert not app.exception,app.exception
assert len(app.file_uploader)==1
app.radio(key='motion_page').set_value(app.radio(key='motion_page').options[1]).run()
assert not app.exception,app.exception
print('metrics', ascii([(m.label, m.value) for m in app.metric][:3]))
assert any(str(m.value)=='12' for m in app.metric)
app.radio(key='motion_page').set_value(app.radio(key='motion_page').options[0]).run()
assert not app.exception
source=next(r for r in app.radio if r.key!='motion_page')
source.set_value(source.options[1]).run()
assert not app.exception
print('archive page OK')
