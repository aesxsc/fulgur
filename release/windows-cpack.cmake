if(NOT CPACK_GENERATOR MATCHES "^NSIS(64)?$")
    return()
endif()

set(config "${CPACK_BUILD_CONFIG}")
if(NOT config)
    set(config "${CPACK_FULGUR_INSTALLER_DEFAULT_CONFIG}")
endif()
set(path_helper "${CPACK_FULGUR_INSTALLER_HELPER_DIR}/${config}/fulgur_installer_path.exe")
if(NOT EXISTS "${path_helper}")
    message(FATAL_ERROR "Build fulgur_installer_path for the installer configuration (${config}).")
endif()
# MakeNSIS 3.10 splits File source paths on the host's directory separator.
cmake_path(NATIVE_PATH path_helper nsis_path_helper)

# Older CPack templates dispatch the legacy remover even with MODIFY_PATH OFF.
file(READ "${CMAKE_ROOT}/Modules/Internal/CPack/NSIS.template.in" nsis_template)
string(REGEX REPLACE "[ \t]+Call un\\.RemoveFromPath([ \t]*[\r\n])" "    Pop $0\\1"
       nsis_template "${nsis_template}")
set(nsis_templates "${CPACK_FULGUR_INSTALLER_HELPER_DIR}/cpack")
file(MAKE_DIRECTORY "${nsis_templates}")
file(WRITE "${nsis_templates}/NSIS.template.in" "${nsis_template}")
list(PREPEND CMAKE_MODULE_PATH "${nsis_templates}")

set(path_command [=[
    InitPluginsDir
    ClearErrors
    File "/oname=$PLUGINSDIR\FulgurPath.exe" "@nsis_path_helper@"
    IfErrors fulgurPathSkipped
    ExecWait '"$PLUGINSDIR\FulgurPath.exe" @action@ "$INSTDIR\bin"' $0
    IfErrors fulgurPathSkipped
    StrCmp $0 "0" fulgurPathDone
    fulgurPathSkipped:
    DetailPrint "Fulgur could not update the machine PATH."
    fulgurPathDone:
    Delete "$PLUGINSDIR\FulgurPath.exe"
    ClearErrors
]=])
set(stop_gpu_session [=[
    IfFileExists "$INSTDIR\bin\fulgur.exe" 0 fulgurGpuStopDone
    ClearErrors
    ExecWait '"$INSTDIR\bin\fulgur.exe" gpu stop' $0
    ClearErrors
    fulgurGpuStopDone:
]=])
set(CPACK_NSIS_EXTRA_PREINSTALL_COMMANDS "${stop_gpu_session}")
set(action add)
string(CONFIGURE "${path_command}" CPACK_NSIS_EXTRA_INSTALL_COMMANDS @ONLY)
set(action remove)
string(CONFIGURE "${path_command}" _fulgur_uninstall_path @ONLY)
set(CPACK_NSIS_EXTRA_UNINSTALL_COMMANDS "${stop_gpu_session}${_fulgur_uninstall_path}")
