"""Build the local preview app with the tennis environment. No system installation."""
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import sysconfig

src = Path(__file__).resolve().parent
app = src.parents[1] / 'Tennis Live.app'
contents = app / 'Contents'
exe = contents / 'MacOS/TennisLive'
lib = Path(sys.prefix) / 'lib'
python = lib / f'libpython{sys.version_info.major}.{sys.version_info.minor}.dylib'
assert python.is_file() and not app.is_symlink()
exe.parent.mkdir(parents=True, exist_ok=True)
(contents/'Resources').mkdir(exist_ok=True)
info = dict(CFBundleName='Tennis Live', CFBundleDisplayName='Tennis Live',
            CFBundleIdentifier='local.ee318.tennis-live', CFBundleExecutable=exe.name,
            CFBundlePackageType='APPL', CFBundleVersion='1', CFBundleShortVersionString='1.0',
            NSHighResolutionCapable=True, LSMultipleInstancesProhibited=True,
            NSCameraUsageDescription='用于预览 LRCP V720P、核对机位及点击 START 后录制网球试抛。影像只保存到本机现场记录。')
(contents/'Info.plist').write_bytes(plistlib.dumps(info))
shutil.copyfile(src/'capture.py', contents/'Resources/capture.py')
subprocess.run(['xcrun','clang','-fobjc-arc','-Wno-deprecated-declarations',
                '-framework','Cocoa','-framework','AVFoundation', '-I'+sysconfig.get_path('include'),
                f'-DENV_HOME="{sys.prefix}"', str(src/'main.m'), str(python),
                '-Wl,-rpath,'+str(lib), '-o',str(exe)],check=True)
subprocess.run(['codesign','--force','--sign','-',str(app)],check=True)
subprocess.run(['codesign','--verify','--strict',str(app)],check=True)
subprocess.run([str(exe),'--check'],check=True)
