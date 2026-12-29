Option Explicit

Dim sh, fso, scriptDir, pyw, cmd
Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)

pyw = FindPythonw()
If pyw = "" Then
  MsgBox "pythonw.exe not found. Put its full path into PYTHONW in this file.", 16, "Local AI TG Bot"
  WScript.Quit 1
End If

cmd = """" & pyw & """ """ & scriptDir & "\bot.py"""
sh.CurrentDirectory = scriptDir
sh.Run cmd, 0, False

Function FindPythonw()
  Dim fixed, paths, p, candidate, exec, out, exe

  fixed = ""
  If fixed <> "" Then
    If fso.FileExists(fixed) Then
      FindPythonw = fixed
      Exit Function
    End If
  End If

  paths = Split(sh.ExpandEnvironmentStrings("%PATH%"), ";")
  For Each p In paths
    If p <> "" Then
      candidate = p & "\pythonw.exe"
      If fso.FileExists(candidate) Then
        FindPythonw = candidate
        Exit Function
      End If
    End If
  Next

  On Error Resume Next
  Set exec = sh.Exec("py -3 -c ""import sys; print(sys.executable)""")
  out = Trim(exec.StdOut.ReadAll())
  exec.Wait
  If Err.Number = 0 And out <> "" Then
    exe = Replace(out, "python.exe", "pythonw.exe")
    If fso.FileExists(exe) Then FindPythonw = exe
  End If
  Err.Clear
  On Error GoTo 0
End Function
