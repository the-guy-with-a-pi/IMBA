#define AppName "IMBA"
#define AppVersion "0.2.0"
#define AppPublisher "IMBA"

[Setup]
AppId={{B4710F10-9DC2-4A9A-8957-4DB695188A41}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={localappdata}\Programs\IMBA
DefaultGroupName=IMBA
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=IMBA-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64

[Files]
Source: "..\dist\IMBA\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\launcher.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\app.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\imba\*.py"; DestDir: "{app}\imba"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\IMBA"; Filename: "{app}\launcher.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\IMBA"; Filename: "{app}\launcher.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"

[Run]
Filename: "{app}\launcher.exe"; Description: "Launch IMBA"; Flags: nowait postinstall skipifsilent
