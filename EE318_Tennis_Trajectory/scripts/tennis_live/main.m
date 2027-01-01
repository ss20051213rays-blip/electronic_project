#import <Cocoa/Cocoa.h>
#import <AVFoundation/AVFoundation.h>
#include <Python.h>

static void alert(NSString *message) {
    NSAlert *a = [[NSAlert alloc] init];
    a.messageText = @"Tennis Live";
    a.informativeText = message;
    [a runModal];
}

static int runPreview(BOOL checkOnly, BOOL analyze) {
    NSURL *bundle = NSBundle.mainBundle.bundleURL;
    NSString *script = [NSBundle.mainBundle pathForResource:@"capture" ofType:@"py"];
    NSString *root = bundle.URLByDeletingLastPathComponent.URLByDeletingLastPathComponent.path;
    int index = -1;
    if (!checkOnly) {
        NSArray *devices = [AVCaptureDevice devicesWithMediaType:AVMediaTypeVideo];
        for (NSUInteger i = 0; i < devices.count; i++) {
            if ([[devices[i] localizedName] isEqualToString:@"LRCP V720P"]) {
                if (index >= 0) { alert(@"发现多个 LRCP V720P，请只连接目标相机。"); return 1; }
                index = (int)i;
            }
        }
        if (index < 0) { alert(@"未找到 LRCP V720P，不会打开其他相机。"); return 1; }
    }
    PyPreConfig pre;
    PyPreConfig_InitIsolatedConfig(&pre);
    pre.utf8_mode = 1;
    if (PyStatus_Exception(Py_PreInitialize(&pre))) return 1;
    PyConfig config;
    PyConfig_InitIsolatedConfig(&config);
    config.write_bytecode = 0;
    config.site_import = 0;
    config.buffered_stdio = 0;
    PyStatus st = PyConfig_SetBytesString(&config, &config.home, ENV_HOME);
    if (!PyStatus_Exception(st)) st = PyConfig_SetBytesString(&config, &config.program_name, ENV_HOME "/bin/python");
    if (!PyStatus_Exception(st)) st = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(st)) { fprintf(stderr,"Python init: %s\n",st.err_msg ?: "unknown"); if (!checkOnly) alert(@"无法加载 tennis 环境。"); return 1; }
    PyObject *packages = PyUnicode_FromFormat("%s/lib/python%d.%d/site-packages",ENV_HOME,PY_MAJOR_VERSION,PY_MINOR_VERSION);
    PyList_Append(PySys_GetObject("path"), packages);
    PyObject *g = PyModule_GetDict(PyImport_AddModule("__main__"));
    PyDict_SetItemString(g, "PROJECT", PyUnicode_DecodeFSDefault(root.fileSystemRepresentation));
    PyDict_SetItemString(g, "DEVICE", PyLong_FromLong(index));
    PyDict_SetItemString(g, "CHECK_ONLY", PyBool_FromLong(checkOnly));
    PyDict_SetItemString(g, "ANALYZE", PyBool_FromLong(analyze));
    FILE *f = script ? fopen(script.fileSystemRepresentation, "rb") : NULL;
    PyObject *result = f ? PyRun_FileEx(f, script.fileSystemRepresentation, Py_file_input, g, g, 1) : NULL;
    if (!result) {
        if (checkOnly && PyErr_Occurred()) { PyErr_Print(); return 1; }
        PyObject *type=NULL,*value=NULL,*trace=NULL;
        PyErr_Fetch(&type,&value,&trace);
        PyObject *text = value ? PyObject_Str(value) : NULL;
        NSString *msg = text ? [NSString stringWithUTF8String:PyUnicode_AsUTF8(text)] : @"找不到采集程序。";
        if (checkOnly) fprintf(stderr,"%s\n",msg.UTF8String); else alert(msg);
        return 1;
    }
    return 0;
}

int main(int argc, char *argv[]) {
    @autoreleasepool {
        if (argc==2 && !strcmp(argv[1],"--check")) return runPreview(YES, YES);
        BOOL analyze = NO;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i],"--analysis")) analyze = YES;
        }
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        [NSApp finishLaunching];
        AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
        if (status == AVAuthorizationStatusNotDetermined) {
            __block BOOL returned = NO;
            [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL granted) {
                dispatch_async(dispatch_get_main_queue(), ^{ returned = YES; });
            }];
            while (!returned) [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.1]];
            status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
        }
        if (status != AVAuthorizationStatusAuthorized) {
            alert(@"Tennis Live 未获得相机权限，未开启相机。请检查系统设置 → 隐私与安全性 → 相机。");
            return 1;
        }
        return runPreview(NO, analyze);
    }
}
