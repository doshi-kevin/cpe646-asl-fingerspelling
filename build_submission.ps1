# Rebuild report.pdf, refresh the submission folder + zip, and push to GitHub. Run from anywhere in PowerShell.
$root = "C:\Projects\646"; $sub = "$root\submission\CpE646_ASL_Fingerspelling"
Set-Location "$root\report"; & C:\tmp_pw\tec\tectonic.exe report.tex
if (-not (Test-Path "$root\report\report.pdf")) { throw "report.pdf not built" }
Copy-Item "$root\report\report.tex","$root\report\report.pdf" "$sub\report\" -Force
Set-Location "$root\submission"; Remove-Item CpE646_ASL_Fingerspelling.zip -ErrorAction SilentlyContinue
Compress-Archive -Path CpE646_ASL_Fingerspelling -DestinationPath CpE646_ASL_Fingerspelling.zip -Force
Set-Location $root; git add -f report/report.pdf; git add -A; git commit -m "Rebuild report PDF"; git push
"Done. Submit: $root\submission\CpE646_ASL_Fingerspelling.zip"
