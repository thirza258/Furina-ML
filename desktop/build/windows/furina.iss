; Furina-ML Desktop installer (Inno Setup 6)
; Built by .github/workflows/desktop-release.yml:
;   ISCC.exe /DAppVersion=1.0.0 furina.iss
; The one-folder PyInstaller output is expected at ..\dist\Furina-ML.

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{7E6C1B38-6D62-49EA-9A6F-F3B5D1D24F72}
AppName=Furina-ML
AppVersion={#AppVersion}
AppPublisher=Furina ML
AppPublisherURL=https://github.com/thirza258/Furina-ML
AppSupportURL=https://github.com/thirza258/Furina-ML/issues
DefaultDirName={autopf}\Furina-ML
DefaultGroupName=Furina-ML
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=Furina-ML-Setup-{#AppVersion}
SetupIconFile=..\..\resources\icons\app.ico
UninstallDisplayIcon={app}\Furina-ML.exe
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
MinVersion=10.0
CloseApplications=yes
RestartApplications=no
ChangesAssociations=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "..\dist\Furina-ML\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Furina-ML"; Filename: "{app}\Furina-ML.exe"
Name: "{group}\Uninstall Furina-ML"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Furina-ML"; Filename: "{app}\Furina-ML.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Furina-ML.exe"; Description: "Launch Furina-ML"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; The app keeps projects in %USERPROFILE%\Furina-ML and configuration in
; %APPDATA%\Furina-ML. The uninstaller deliberately leaves both alone.
Type: filesandordirs; Name: "{app}"