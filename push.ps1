$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\electrolux\Desktop\codehub\github\luxon'
cmd /c "cargo test 2>&1" | Select-String -Pattern '^test result|FAILED|panicked' | ForEach-Object { $_.Line }
Remove-Item b.ps1 -ErrorAction SilentlyContinue
git add -A -- . ':!*.log'
git status --short | Select-Object -First 40
git -c user.name=nikhilsaps -c user.email=nikhilsaps@users.noreply.github.com commit -m "M9: context meter + auto-compact, thinking blocks, KV cache type + max-ctx fit, VRAM fit badges, llama.cpp runtime downloader, Ctrl+K palette, /prompts, full-text search, Markdown export, quick-ask hotkey + tray, idle unload, job-object child cleanup, DPAPI-encrypted keys, update check, Fermion preset" 2>&1 | Select-Object -Last 3
$pat = [regex]::Match((Get-Content C:\Users\electrolux\Desktop\codehub\github\.env -Raw),'GITHUB_PAT\s*=\s*(\S+)').Groups[1].Value.Trim()
git push "https://nikhilsaps:$pat@github.com/nikhilsaps/luxon.git" main 2>&1 | Select-Object -Last 4
Write-Output ("LOCAL:" + (git rev-parse HEAD))
Write-Output ("REMOTE:" + ((git ls-remote "https://nikhilsaps:$pat@github.com/nikhilsaps/luxon.git" main) -split "\s")[0])
