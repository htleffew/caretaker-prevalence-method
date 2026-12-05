@echo off
setlocal
set "REPO=%~dp0.."
set "VENV=%TEMP%\nogold-prevalence-check-venv"
if exist "%VENV%" rmdir /s /q "%VENV%"
py -3.13 -m venv "%VENV%" || exit /b 1
"%VENV%\Scripts\python.exe" -m pip install --quiet "%REPO%[test]" || exit /b 1
rem Run from a neutral folder so the tests import the installed package, not the source tree.
pushd "%VENV%"
"%VENV%\Scripts\python.exe" -m pytest "%REPO%\tests" -q -p no:cacheprovider || (popd & exit /b 1)
"%VENV%\Scripts\python.exe" -c "import nogold_prevalence; print('installed', nogold_prevalence.__version__, nogold_prevalence.__file__)" || (popd & exit /b 1)
"%VENV%\Scripts\nogold-audit-estimate.exe" "%REPO%\examples\caretaker_counts.json" || (popd & exit /b 1)
popd
echo CHECK PASSED
exit /b 0
