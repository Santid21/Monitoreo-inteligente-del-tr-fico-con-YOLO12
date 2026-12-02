; Instalador de Windows para el Monitor de Tráfico (YOLO12 + U-Net + CustomTkinter)
;
; Requisitos antes de compilar:
;   1. Haber exportado el modelo en la carpeta modelo\
;   2. Haber creado el ejecutable:    uv run pyinstaller MonitorTrafico.spec --noconfirm
;   3. Tener el icono en:             assets\icono.ico
;
; Luego abre este archivo con Inno Setup y presiona Compile (Ctrl + F9).
; El instalador queda en: instalador\salida\MonitorTrafico_Setup_1.0.0.exe

#define MyAppName "Monitor de Tráfico"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "Universidad Autónoma de Occidente"
#define MyAppURL "https://www.uao.edu.co/"
#define MyAppExeName "MonitorTrafico.exe"
#define MyAppFolder "MonitorTrafico"

[Setup]
AppId={{B7941D6C-3A19-4F27-98F5-4D6E82B19C4A}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}

SourceDir=..
OutputDir=instalador\salida
OutputBaseFilename=MonitorTrafico_Setup_{#MyAppVersion}

DefaultDirName={autopf}\{#MyAppFolder}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequiredOverridesAllowed=dialog

LicenseFile=license.txt
SetupIconFile=assets\icono.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}

ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "dist\{#MyAppFolder}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{localappdata}\MonitorTrafico"
