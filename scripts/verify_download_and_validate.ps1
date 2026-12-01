$pid = 28332
$cleanPath = 'D:\Embedded_Local_AI_Robot\models\Qwen3-4B-Q4_K_M.clean.gguf'
$hashOut = 'D:\Embedded_Local_AI_Robot\temp_gguf_split\clean_hash.txt'
$splitOut = 'D:\Embedded_Local_AI_Robot\temp_gguf_split\clean_split.txt'
$checkOut = 'D:\Embedded_Local_AI_Robot\temp_gguf_split\clean_check.txt'

# Wait for the downloader process to exit
Write-Output "Monitor started for PID $pid" > 'D:\Embedded_Local_AI_Robot\temp_gguf_split\verify_log.txt'
while (Get-Process -Id $pid -ErrorAction SilentlyContinue) {
    $s = Get-Item $cleanPath -ErrorAction SilentlyContinue
    if ($s) { Write-Output "Downloading: $($s.Length) bytes at $(Get-Date)" >> 'D:\Embedded_Local_AI_Robot\temp_gguf_split\verify_log.txt' }
    Start-Sleep -Seconds 10
}
Write-Output "Downloader PID $pid exited at $(Get-Date)" >> 'D:\Embedded_Local_AI_Robot\temp_gguf_split\verify_log.txt'

# Compute SHA256
if (Test-Path $cleanPath) {
    try {
        Get-FileHash $cleanPath -Algorithm SHA256 | Out-File -FilePath $hashOut -Encoding utf8
    } catch {
        Write-Output "Get-FileHash failed: $_" >> 'D:\Embedded_Local_AI_Robot\temp_gguf_split\verify_log.txt'
    }

    # Run llama-gguf-split --dry-run
    $ggufSplit = 'C:\Users\MYPC\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-gguf-split.exe'
    & $ggufSplit --dry-run $cleanPath 'C:\Windows\Temp\gguf-verify' *> $splitOut 2>&1

    # Run llama.exe check-tensors
    $llama = 'C:\Users\MYPC\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama.exe'
    & $llama cli --model $cleanPath --check-tensors --threads 1 *> $checkOut 2>&1

    Write-Output "Verification completed at $(Get-Date)" >> 'D:\Embedded_Local_AI_Robot\temp_gguf_split\verify_log.txt'
} else {
    Write-Output "Clean file not found at $cleanPath" >> 'D:\Embedded_Local_AI_Robot\temp_gguf_split\verify_log.txt'
}
