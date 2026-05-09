echo "resolution.width x resolution.height"
ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 $1
echo "num_frames"
ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of default=noprint_wrappers=1:nokey=1 $1
echo "fps"
ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of default=noprint_wrappers=1:nokey=1 $1
