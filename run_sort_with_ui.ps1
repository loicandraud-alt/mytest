<#
Script PowerShell affichant une interface graphique pour lancer la commande
`%PYTHON_EXECUTABLE% %DFL_ROOT%\main.py sort --input-dir <dossier>\aligned`.
L'utilisateur peut sélectionner le dossier `data_dst` (ou équivalent) avant l'exécution.
#>

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

[System.Windows.Forms.Application]::EnableVisualStyles()

$form = New-Object System.Windows.Forms.Form
$form.Text = "Lancer le tri (sort)"
$form.Size = New-Object System.Drawing.Size(520, 200)
$form.StartPosition = "CenterScreen"
$form.MaximizeBox = $false
$form.FormBorderStyle = "FixedDialog"

$infoLabel = New-Object System.Windows.Forms.Label
$infoLabel.Text = "Sélectionnez le dossier data_dst contenant le sous-dossier 'aligned'."
$infoLabel.AutoSize = $true
$infoLabel.Location = New-Object System.Drawing.Point(12, 15)

$pathBox = New-Object System.Windows.Forms.TextBox
$pathBox.Size = New-Object System.Drawing.Size(360, 20)
$pathBox.Location = New-Object System.Drawing.Point(15, 45)

$browseButton = New-Object System.Windows.Forms.Button
$browseButton.Text = "Parcourir..."
$browseButton.Size = New-Object System.Drawing.Size(110, 23)
$browseButton.Location = New-Object System.Drawing.Point(380, 43)
$browseButton.Add_Click({
    $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
    $dialog.Description = "Choisissez le dossier data_dst"
    if ($pathBox.Text) {
        $dialog.SelectedPath = $pathBox.Text
    }

    if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        $pathBox.Text = $dialog.SelectedPath
    }
})

$runButton = New-Object System.Windows.Forms.Button
$runButton.Text = "Lancer la commande"
$runButton.Size = New-Object System.Drawing.Size(150, 30)
$runButton.Location = New-Object System.Drawing.Point(120, 100)
$runButton.Add_Click({
    $selectedPath = $pathBox.Text.Trim()

    if (-not $selectedPath) {
        [System.Windows.Forms.MessageBox]::Show("Veuillez choisir un dossier avant de lancer la commande.", "Chemin manquant", 'OK', 'Warning') | Out-Null
        return
    }

    if (-not (Test-Path -Path $selectedPath -PathType Container)) {
        [System.Windows.Forms.MessageBox]::Show("Le dossier indiqué n'existe pas.", "Chemin invalide", 'OK', 'Error') | Out-Null
        return
    }

    $alignedPath = Join-Path -Path $selectedPath -ChildPath "aligned"
    if (-not (Test-Path -Path $alignedPath -PathType Container)) {
        [System.Windows.Forms.MessageBox]::Show("Le sous-dossier 'aligned' est introuvable dans le dossier sélectionné.", "Dossier manquant", 'OK', 'Error') | Out-Null
        return
    }

    $command = "call _internal\setenv.bat && `"%PYTHON_EXECUTABLE%`" `"%DFL_ROOT%\main.py`" sort --input-dir `"$alignedPath`""

    try {
        $processInfo = New-Object System.Diagnostics.ProcessStartInfo
        $processInfo.FileName = "cmd.exe"
        $processInfo.Arguments = "/c $command"
        $processInfo.WorkingDirectory = if ($PSScriptRoot) { $PSScriptRoot } else { Get-Location }
        $processInfo.UseShellExecute = $false
        $processInfo.RedirectStandardOutput = $true
        $processInfo.RedirectStandardError = $true

        $process = [System.Diagnostics.Process]::Start($processInfo)
        $stdout = $process.StandardOutput.ReadToEnd()
        $stderr = $process.StandardError.ReadToEnd()
        $process.WaitForExit()

        $message = "Commande terminée avec le code $($process.ExitCode)." + `
            "`r`n`r`nSortie:`r`n$stdout" + `
            (if ($stderr) { "`r`nErreurs:`r`n$stderr" } else { "" })

        [System.Windows.Forms.MessageBox]::Show($message, "Exécution terminée") | Out-Null
    }
    catch {
        [System.Windows.Forms.MessageBox]::Show("Impossible de lancer la commande : `n$($_.Exception.Message)", "Erreur", 'OK', 'Error') | Out-Null
    }
})

$cancelButton = New-Object System.Windows.Forms.Button
$cancelButton.Text = "Fermer"
$cancelButton.Size = New-Object System.Drawing.Size(100, 30)
$cancelButton.Location = New-Object System.Drawing.Point(300, 100)
$cancelButton.Add_Click({ $form.Close() })

$form.Controls.AddRange(@($infoLabel, $pathBox, $browseButton, $runButton, $cancelButton))
[void]$form.ShowDialog()
