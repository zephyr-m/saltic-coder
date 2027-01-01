# Обучение Dory на домашней видеокарте с Windows (ZEP-429). Одна команда, она же продолжает после обрыва:
#   powershell -c "irm https://raw.githubusercontent.com/zephyr-m/saltic-coder/main/home/dory.ps1 | iex"
# Проверяет компьютер, открывает окно с обучением и сразу заканчивается: сидеть рядом никому не нужно.
& {
    $raw = 'https://raw.githubusercontent.com/zephyr-m/saltic-coder/main/home'
    $dir = Join-Path $HOME 'dory'
    try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }
    function Say($text) { Write-Host "> $text" }

    if (Test-Path "$dir\result.zip") {
        Say "Уже обучено. Отправь Зефиру файл $dir\result.zip"
        return
    }

    # Docker: нет — поставить, выключен — включить
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Say 'Docker Desktop не найден, ставлю (Windows спросит разрешение)'
        winget install -e --id Docker.DockerDesktop --accept-source-agreements --accept-package-agreements
        throw 'СТОП: перезагрузи компьютер, один раз открой Docker Desktop и запусти эту же команду ещё раз.'
    }
    $null = docker ps -q
    if ($LASTEXITCODE -ne 0) {
        Say 'Включаю Docker Desktop'
        $app = "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe"
        if (Test-Path $app) { Start-Process $app }
        foreach ($i in 1..36) {
            Start-Sleep 5
            $null = docker ps -q
            if ($LASTEXITCODE -eq 0) { break }
        }
        if ($LASTEXITCODE -ne 0) { throw 'СТОП: Docker Desktop не отвечает. Открой его и запусти эту же команду ещё раз.' }
    }

    $state = "$(docker ps -a --filter 'name=^dory$' --format '{{.State}}')".Trim()
    if ($state -ne 'running') {
        $card = "$(nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv,noheader,nounits | Select-Object -First 1)"
        $name, $driver, $free = $card -split ',\s*'
        if (-not $free) { throw 'СТОП: не вижу видеокарту NVIDIA. Поставь свежий драйвер с nvidia.com/drivers.' }
        Say "$name, драйвер $driver, свободно $free МБ"
        if ([int]($driver -split '\.')[0] -lt 580) { throw "СТОП: драйвер $driver старый, нужен 580 или новее: nvidia.com/drivers." }
        if ([int]$free -lt 21000) { throw "СТОП: на карте свободно $free МБ, нужно 21000. Закрой игры и браузер, запусти эту же команду ещё раз." }
        $disk = [math]::Floor((Get-PSDrive $env:SystemDrive[0]).Free / 1GB)
        $need = if ($env:DORY_DISK) { [int]$env:DORY_DISK } else { 40 }  # 0 — если Docker хранит данные на другом диске
        if (-not $state -and $disk -lt $need) { throw "СТОП: на диске $env:SystemDrive свободно $disk ГБ, нужно $need." }
        $ram = [math]::Floor([long](docker info --format '{{.MemTotal}}') / 1GB)
        if ($ram -lt 11) { Say "ВНИМАНИЕ: у Docker только $ram ГБ памяти, может не хватить. Как добавить: README.md рядом со скриптом." }

        New-Item -ItemType Directory -Force $dir | Out-Null
        Invoke-WebRequest "$raw/dory.sh" -OutFile "$dir\dory.sh" -UseBasicParsing -ErrorAction Stop
    }

    # Окно с обучением: не даёт Windows уснуть, пока открыто; настройки сна не трогает
    $window = @'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }
$Host.UI.RawUI.WindowTitle = 'Dory учится писать на Saltic'
$awake = Add-Type -Name Awake -Namespace Dory -PassThru -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
$null = $awake::SetThreadExecutionState([uint32]2147483649)
Write-Host 'Это окно не закрывай: пока оно открыто, компьютер не уснёт. Свернуть можно.'
$dir = $PSScriptRoot
$state = "$(docker ps -a --filter 'name=^dory$' --format '{{.State}}')".Trim()
if (-not $state) {
    docker run -d --name dory --gpus all --shm-size 4g -v dory-work:/root/work -v dory-cache:/root/.cache -v "${dir}:/result" IMAGE bash /result/dory.sh
} elseif ($state -ne 'running') {
    docker start dory
}
docker logs -f --tail 200 dory
$code = "$(docker wait dory)".Trim()
if ($code -eq '0' -and (Test-Path "$dir\result.zip")) {
    Write-Host "ГОТОВО. Отправь Зефиру файл $dir\result.zip"
    explorer "/select,$dir\result.zip"
} else {
    Write-Host "Остановилось, код $code. Запусти ту же команду ещё раз: продолжит с последнего сохранения."
}
Read-Host 'Enter закроет окно'
'@
    $window = $window.Replace('IMAGE', 'pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime')
    [IO.File]::WriteAllText("$dir\window.ps1", $window, [Text.UTF8Encoding]::new($true))
    Start-Process powershell -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$dir\window.ps1`""
    Say 'Открыла окно с обучением, дальше всё идёт само, около 4-5 часов. Следить не нужно.'
    Say "В конце появится $dir\result.zip: его отправить Зефиру."
}
