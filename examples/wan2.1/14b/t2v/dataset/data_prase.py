import os

# def get_mp4_files(folder_path):
#     """
#     遍历文件夹，获取所有 .mp4 文件的绝对路径，并生成指定格式的列表
#     """
#     result = []
#     for root, dirs, files in os.walk(folder_path):
#         for file in files:
#             if file.endswith(".mp4"):
#                 absolute_path = os.path.abspath(os.path.join(root, file))
#                 result.append({
# 	"path": absolute_path,
# 	"cap": "Video discrimination1.",
# 	"num_frames": 130,
# 	"fps": 30,
# 	"resolution": {
# 		"height": 720,
# 		"width": 1280
# 	}
# })
#     return result

# # 使用示例
# if __name__ == "__main__":
#     folder = "/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/14b/t2v/dataset/videos"  # 替换为你要遍历的文件夹路径
#     mp4_list = get_mp4_files(folder)
    
#     # 打印结果
#     import json
#     print(json.dumps(mp4_list, indent=4, ensure_ascii=False))
#     f = open("/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/14b/t2v/dataset/data1.json", "w")
#     f.write(json.dumps(mp4_list, indent=4, ensure_ascii=False))
#     f.close()


import os
import cv2
from pathlib import Path

def get_video_info(video_path):
    """
    获取视频的基本信息：帧数、帧率、分辨率
    返回一个字典，包含所需字段
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return None

    # 获取总帧数（可能是浮点数，需要四舍五入取整）
    num_frames_raw = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    num_frames = int(round(num_frames_raw))  # 四舍五入取整
    
    # 获取帧率（四舍五入取整）
    fps_raw = cap.get(cv2.CAP_PROP_FPS)
    fps = int(round(fps_raw))
    
    # 获取宽度和高度（分辨率本身就是整数，直接取整即可）
    width_raw = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height_raw = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    width = int(round(width_raw))
    height = int(round(height_raw))
    
    cap.release()
    
    return {
        "path": video_path,
        "cap":"",
        "num_frames": num_frames,  # 根据你的期望格式转为字符串
        "fps": fps,
        "resolution": {
            "height": height,
            "width": width
        }
    }

def scan_mp4_files(root_dir):
    """
    遍历 root_dir 文件夹，获取所有 .mp4 文件的绝对路径
    返回路径列表
    """
    mp4_files = []
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith('.mp4'):
                abs_path = os.path.abspath(os.path.join(root, file))
                mp4_files.append(abs_path)
    return mp4_files

def main():
    # 请修改为你要遍历的文件夹路径
    target_folder = "/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/14b/t2v/dataset/videos"  # 例如: "/data/videos"
    
    # 1. 获取所有 mp4 文件的绝对路径
    mp4_paths = scan_mp4_files(target_folder)
    
    # 2. 存储最终结果的列表
    result_list = []
    
    for path in mp4_paths:
        print(f"正在处理: {path}")
        video_info = get_video_info(path)
        if video_info is not None:
            result_list.append(video_info)
    
    # 3. 打印最终结果（示例输出）
    print("\n最终结果：")
    import json
    print(json.dumps(result_list, indent=2, ensure_ascii=False))
    f = open("/train28/bitbrain/permanent/gblu2/version_release/wan2.1/MindSpeed-MM-master/examples/wan2.1/14b/t2v/dataset/data.json", "w")
    f.write(json.dumps(result_list, indent=4, ensure_ascii=False))
    f.close()
    
    # 如果需要，可以返回 result_list 供后续使用
    return result_list

if __name__ == "__main__":
    result = main()