:: cmd
@ECHO OFF
set BASE_URI=https://anet_accel-anet_accel_rt.s3.eu-west-2.amazonaws.com
set HRT_VERSION=4.24.0
set REMOTE_HEF_DIR=AnetAccel8/%HRT_VERSION%/HEFS
set LOCAL_EXAMPLES_HEF_DIR=..\libanet_accel_rt\examples\hefs
set EXAMPLES_HEFS=(multi_network_shortcut_net.hef shortcut_net.hef shortcut_net_nv12.hef)

if not exist %LOCAL_EXAMPLES_HEF_DIR% mkdir %LOCAL_EXAMPLES_HEF_DIR%

ECHO Downloading HEFs from S3
(for %%h in %EXAMPLES_HEFS% do (
	powershell -c "wget %BASE_URI%/%REMOTE_HEF_DIR%/%%h -outfile %LOCAL_EXAMPLES_HEF_DIR%\%%h"
))
