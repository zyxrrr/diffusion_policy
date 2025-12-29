import os
import re
import ast
import pandas as pd
import numpy as np
import pickle
from PIL import Image
import matplotlib.pyplot as plt

class DataParser(object):
    def __init__(self, data_dir, volunteer_info_path, target_length, nobs, imu_id = 1):
        self.data_dir = data_dir
        self.datas = []
        self.parsed_seqs = []
        self.volunteer_info_path = volunteer_info_path
        self.target_length = target_length
        self.nobs = nobs
        self.init_datas()
    
        self.condition_cols = [  
                            # 'time_diff_ms', 
                            # 肩部动作
                            # 'S_Int_exterrot', 'S_Flex_Ext', 'S_Abdu_Addu',
                            # 志愿者信息
                            # 'Age', 'Hight', 
                            # 'Right_upper_arm_length', 'Right_forearm_length', 'Right_palm_length', 'Total_right_arm_length',
                            # 动作类型
                            'motion_one_hot_0', 'motion_one_hot_1', 'motion_one_hot_2', 'motion_one_hot_3',
                        ]

        self.generated_cols = [  # 基本加速度信息
                            'AccelerationX', 'AccelerationY', 'AccelerationZ',
                            'AngularVelocityX', 'AngularVelocityY', 'AngularVelocityZ',
                            'EulerAnglesX', 'EulerAnglesY', 'EulerAnglesZ', 'Quaternion1',
                            'Quaternion2', 'Quaternion3', 'Quaternion4',
                            'pitch', 'yaw', 
                            # 肘关节
                            'Elbow', 'Radioulnar',
                            # 指关节
                            'Thumb_Proximal','Thumb_Intermediate', 'Thumb_Distal', 'Index_Proximal',
                            'Index_Intermediate', 'Index_Distal', 'Middle_Proximal',
                            'Middle_Intermediate', 'Middle_Distal', 'Ring_Proximal',
                            'Ring_Intermediate', 'Ring_Distal', 'Pinky_Proximal',
                            'Pinky_Intermediate', 'Pinky_Distal',
                            'I_Mangle', 'M_Rangle', 'R_Langle', 'T_Iangle',
                        ]

    def init_datas(self):
        for root, dirs, files in os.walk(self.data_dir):
            if len(files) > 0:
                motion = root.split("/")[-3]
                postion = root.split("/")[-1]
                if ("left_mid_ges" not in postion):
                    continue
                # seq_index_str = root.split("/")[-1]
                # if "x" in seq_index_str:
                #     # print(f'invalid seq_index_str in root {root}')
                #     continue

                # seq_indx = int(root.split("/")[-1].strip("_y"))
                # volunteer = root.split("/")[-2]
                # motion = root.split("/")[-3]
                # volunteer_indx = int(re.search(r"\d+", volunteer).group())

                # assert 'imuData.csv' in files and 'socketData.csv' in files
                if not ("imuData.xlsx" in files and "socketData.xlsx" in files):
                    # print(f"invalid root={root}")
                    continue

                print(f"valid path={root}")
                imu_data_path = os.path.abspath(os.path.join(root, "imuData.xlsx"))
                socket_data_path = os.path.abspath(os.path.join(root, "socketData.xlsx"))
                colorImg = os.listdir(root+"/colorImg")
                captured_frames = os.listdir(root+"/captured_frames")
                depthScale = os.listdir(root+"/depthScale")
                

                self.datas.append(
                    {
                        "motion": motion,
                        # "volunteer": volunteer,
                        # "seq_indx": seq_indx,
                        # "volunteer_indx": volunteer_indx,
                        "imu_data_path": imu_data_path,
                        "socket_data_path": socket_data_path,
                        "img_path": root,
                    }
                )

    def parse_datas(self):
        def _merge_imu_and_socket(imu_data_path, sockt_data_path, img_path):
            imu = pd.read_excel(imu_data_path)
            socket = pd.read_excel(sockt_data_path)
            imu["time"] = imu["time"].str.strip()
            socket["time"] = socket["time"].str.strip()
            imu["time"] = pd.to_datetime(imu["time"], format="%Y/%m/%d-%H:%M:%S.%f")
            socket["time"] = pd.to_datetime(socket["time"], format="%Y/%m/%d-%H:%M:%S.%f")
            imu = imu.drop_duplicates(subset=["time", "collection_time"], keep="first")
            socket = socket.drop_duplicates(subset=["time"], keep="first")

            colorImg = os.listdir(img_path+"/colorImg")
            captured_frames = os.listdir(img_path+"/captured_frames")
            depthScale = os.listdir(img_path+"/depthScale")
            colorImg = [item.replace(".png", "") for item in colorImg]
            captured_frames = [item.replace(".jpg", "") for item in captured_frames]
            depthScale = [item.replace(".npy", "") for item in depthScale]
            colorImg_time = pd.to_datetime(colorImg, format="%Y%m%d-%H%M%S-%f")
            captured_frames_time = pd.to_datetime(captured_frames, format="%Y%m%d-%H%M%S-%f")
            depthScale_time = pd.to_datetime(depthScale, format="%Y%m%d-%H%M%S-%f")



            print(img_path + "   IMU 1 cnt: ", sum(imu["IMU"] == 1), "IMU 2 cnt: ", sum(imu["IMU"] == 2))
            if (sum(imu["IMU"] == 1) > sum(imu["IMU"] == 2)):
                rows_to_drop = imu[imu["IMU"] == 2].index
                imu = imu.drop(rows_to_drop)
            else:
                rows_to_drop = imu[imu["IMU"] == 1].index
                imu = imu.drop(rows_to_drop)
                print("drop IMU 2 datas")
                return None

            imu.columns = imu.columns.str.replace(" ", "", regex=False)
            # imu = _split_col(imu, "Acceleration")
            # imu = _split_col(imu, "Angularvelocity")
            # imu = _split_col(imu, "Eulerangle")
            # imu = _split_col(imu, "quaternion", 4)

            # 获取时间列的最小值和最大值
            imu_start_time = imu['time'].min()
            imu_end_time = imu['time'].max()
            socket_start_time = socket['time'].min()
            socket_end_time = socket['time'].max()
            colorImg_sta = colorImg_time.min()
            colorImg_end = colorImg_time.max()
            captured_frames_sta = captured_frames_time.min()
            captured_frames_end = captured_frames_time.max()
            depthScale_sta = depthScale_time.min()
            depthScale_end = depthScale_time.max()

            start_time = max(imu_start_time, socket_start_time, captured_frames_sta, colorImg_sta, depthScale_sta)
            end_time = min(imu_end_time, socket_end_time, colorImg_end, captured_frames_end, depthScale_end)

            # 生成完整的时间序列
            imu_times_all = pd.date_range(start=imu_start_time, end=imu_end_time, freq='10ms')
            socket_times_all = pd.date_range(start=socket_start_time, end=socket_end_time, freq='10ms')
            all_dates_last = pd.date_range(start=start_time, end=end_time, freq='10ms')
            all_dates_last = pd.date_range(start=start_time, end=end_time, freq='100ms')

            imu = imu.set_index("time")
            imu = imu.reindex(imu_times_all)
            imu = imu.interpolate(method='linear')

            socket = socket.set_index("time")
            socket = socket.reindex(socket_times_all)
            socket = socket.interpolate(method='linear')

            imu = imu.reindex(all_dates_last)
            socket = socket.reindex(all_dates_last)


            imu = imu.drop(columns=["collection_time"], errors="ignore")
            # socket = socket.drop(columns=["pitch", "yaw"], errors="ignore")
            imu_cp = imu.copy()
            socket_reidx = socket.reindex(imu_cp.index, method="nearest", tolerance="10ms")
            imu_cp = imu_cp.join(socket_reidx, how="left")


            colorImg_idx = colorImg_time.reindex(all_dates_last, method="nearest", tolerance="100ms")[1]
            captured_frames_idx = captured_frames_time.reindex(all_dates_last, method="nearest", tolerance="100ms")[1]
            depthScale_idx = depthScale_time.reindex(all_dates_last, method="nearest", tolerance="100ms")[1]
            colorImg_ = colorImg_time[colorImg_idx]
            captured_ = captured_frames_time[captured_frames_idx]
            depthScale_ = depthScale_time[depthScale_idx]


            colorImg_ = colorImg_.strftime("%Y%m%d-%H%M%S-%f")
            captured_ = captured_.strftime("%Y%m%d-%H%M%S-%f")
            depthScale_ = depthScale_.strftime("%Y%m%d-%H%M%S-%f")
            nat_pad_index = pd.DatetimeIndex([pd.NaT] * (len(imu_cp) - len(colorImg_)))
            colorImg_.append(nat_pad_index)
            nat_pad_index = pd.DatetimeIndex([pd.NaT] * (len(imu_cp) - len(captured_)))
            captured_.append(nat_pad_index)
            nat_pad_index = pd.DatetimeIndex([pd.NaT] * (len(imu_cp) - len(depthScale_)))
            depthScale_.append(nat_pad_index)

            imu_cp.insert(loc=1, column="color", value=(colorImg_))
            imu_cp.insert(loc=1, column="captured", value=(captured_))
            imu_cp.insert(loc=1, column="depth", value=(depthScale_))

            merged_df = imu_cp.reset_index()
            # print(merged_df.columns)
            return merged_df

        def _get_row_by_id(df, target_id):
            result = df[df["ID"] == target_id]
            if result.empty:
                print(f"can not find id={target_id}")
                return pd.DataFrame()
            return result

        def _split_col(df, col_name, dims=3):
            def _str_to_list_str(s):
                try:
                    return s.replace('  ', ', ').replace(' ', ',').replace('[,', '[').replace(',]', ']').replace(',,', ',').replace(',,', ',').replace(',,', ',').replace(',,', ',').replace(',,', ',').replace(',,', ',').replace(',,', ',')
                except ValueError as e:
                    print(f"Error converting string to list: {e}")
                    return None
            
            if dims == 3:
                df[[f"{col_name}_x", f"{col_name}_y", f"{col_name}_z"]] = pd.DataFrame(
                    df[f"{col_name}"].apply(ast.literal_eval).tolist(), index=df.index
                )
            elif dims == 4:
                df[
                    [f"{col_name}_x", f"{col_name}_y", f"{col_name}_z", f"{col_name}_w"]
                ] = pd.DataFrame(
                    df[f"{col_name}"].apply(_str_to_list_str).apply(ast.literal_eval).tolist(), index=df.index
                )
            else:
                raise RuntimeError(f"invalid dims={dims}")
            df = df.drop(f"{col_name}", axis=1)
            return df


        def _pad_or_truncate_df(df, target_length=450):
            current_length = len(df)
            
            if current_length > target_length:
                return df.iloc[:target_length].copy()
            elif current_length < target_length:
                rows_to_add = target_length - current_length
                last_row = df.iloc[[-1]]  # 使用iloc[[-1]]保持DataFrame结构
                additional_rows = pd.concat([last_row] * rows_to_add, ignore_index=True)
                return pd.concat([df, additional_rows], ignore_index=True)
            else:
                return df.copy()

        # volunteer_df = pd.read_csv(self.volunteer_info_path)
        max_len = 0
        for i, data in enumerate(self.datas):
            merged_df_reset = _merge_imu_and_socket(data["imu_data_path"], data["socket_data_path"], data["img_path"])
            if merged_df_reset is None:
                continue
            if (merged_df_reset.isna().any().any()):
                print(f"path {data['img_path']} has nan data")
                continue
            # volunteer_info = _get_row_by_id(volunteer_df, data["volunteer_indx"])
            # # self.datas[i]['merged_df_reset'] = merged_df_reset

            # # 将 a 广播（重复）到 b 的行数
            # volunteer_broadcasted = volunteer_info.loc[
            #     volunteer_info.index.repeat(len(merged_df_reset))
            # ].reset_index(drop=True)
            # volunteer_broadcasted.index = merged_df_reset.index  # 对齐索引

            # # 横向拼接（扩展列）
            # merged_df_reset = pd.concat(
            #     [merged_df_reset, volunteer_broadcasted], axis=1
            # )

            merged_df_reset["motion"] = data["motion"]
            # merged_df_reset["volunteer"] = data["volunteer"]
            # merged_df_reset["seq_indx"] = data["seq_indx"]
            # merged_df_reset["volunteer_indx"] = data["volunteer_indx"]

            merged_df_reset.columns = merged_df_reset.columns.str.replace(" ", "", regex=False)
            merged_df_reset.columns = merged_df_reset.columns.str.replace("/", "_", regex=False)
            merged_df_reset.columns = merged_df_reset.columns.str.replace("-", "_", regex=False)

            # merged_df_reset = _split_col(merged_df_reset, "Acceleration")
            # merged_df_reset = _split_col(merged_df_reset, "Angularvelocity")
            # merged_df_reset = _split_col(merged_df_reset, "Eulerangle")
            # merged_df_reset = _split_col(merged_df_reset, "quaternion", 4)

            # merged_df_reset['time_diff'] = merged_df_reset['time'].diff()
            # merged_df_reset['time_diff_ms'] = merged_df_reset['time_diff'].dt.total_seconds() * 1000
            # merged_df_reset['time_diff_ms'] = merged_df_reset['time_diff_ms'].fillna(0).astype(int)

            # one_hot = pd.get_dummies(merged_df_reset['motion'], prefix='motion').astype(int)
            # merged_df_reset = pd.concat([merged_df_reset, one_hot], axis=1)

            categories = ['opposition_t_i', 'opposition_t_m', 'pick_up_a_mark_pen', 'pick_up_a_tennis_ball']
            num_classes = 4
            merged_df_reset['motion_one_hot_0'] = 0
            merged_df_reset['motion_one_hot_1'] = 0
            merged_df_reset['motion_one_hot_2'] = 0
            merged_df_reset['motion_one_hot_3'] = 0
            category_to_idx = {cat: idx for idx, cat in enumerate(categories)}

            def _set_onehot(row):
                motion = row['motion']
                vec = [0] * num_classes
                idx = category_to_idx.get(motion)
                if idx is not None:
                    vec[idx] = 1
                return pd.Series(vec, index=['motion_one_hot_0', 'motion_one_hot_1', 'motion_one_hot_2', 'motion_one_hot_3'])

            one_hot_cols = merged_df_reset.apply(_set_onehot, axis=1)
            merged_df_reset[['motion_one_hot_0', 'motion_one_hot_1', 'motion_one_hot_2', 'motion_one_hot_3']] = one_hot_cols

            captured = merged_df_reset["captured"]
            color = merged_df_reset["color"]
            depth = merged_df_reset["depth"]
            merged_df_reset = merged_df_reset.apply(pd.to_numeric, errors='coerce').astype('float64')

            merged_df_reset_ = merged_df_reset.interpolate(method='linear')
            # print(merged_df_reset_ - merged_df_reset_)
            merged_df_reset = merged_df_reset_.ffill()
            merged_df_reset = merged_df_reset.bfill()

            merged_df_reset = _pad_or_truncate_df(merged_df_reset, self.target_length)
            captured = _pad_or_truncate_df(captured, self.target_length)
            color = _pad_or_truncate_df(color, self.target_length)
            depth = _pad_or_truncate_df(depth, self.target_length)

            nobs = self.nobs
            colorImg = os.listdir(data["img_path"]+"/colorImg")
            captured_frames = os.listdir(data["img_path"]+"/captured_frames")
            depthScale = os.listdir(data["img_path"]+"/depthScale")

            use_img_sample = 1
            data_list = []
            for i in range(nobs):
                if use_img_sample == 1:
                    item = np.load(data["img_path"] + "/depthScale/" + depth[i][:-3] + ".npy")
                else:
                    item = np.load(data["img_path"] + "/depthScale/" + depthScale[i])
                data_list.append(item)
            depth_data = np.array(data_list)
            data_list = []
            for i in range(nobs):
                if use_img_sample == 1:
                    item = Image.open(data["img_path"] + "/captured_frames/" + captured[i][:-3] + ".jpg").convert('RGB')
                else:
                    item = Image.open(data["img_path"] + "/captured_frames/" + captured_frames[i]).convert('RGB')
                data_list.append(np.array(item))
            captured_data = np.array(data_list)
            data_list = []
            for i in range(nobs):
                if use_img_sample == 1:
                    item = Image.open(data["img_path"] + "/colorImg/" + color[i][:-3] + ".png").convert('RGB')
                else:
                    item = Image.open(data["img_path"] + "/colorImg/" + colorImg[i]).convert('RGB')
                data_list.append(np.array(item))
            colorImg_data = np.array(data_list)
            
            self.parsed_seqs.append((merged_df_reset[self.condition_cols], merged_df_reset[self.generated_cols], data["img_path"], captured_data, colorImg_data, depth_data))


    def dump(self, pkl_path):
        self.parsed_seqs[0][1]["AccelerationX"]
        print(f"data len:{len(self.parsed_seqs)}")
        with open(pkl_path, 'wb') as f:
            pickle.dump(self.parsed_seqs, f)

    def print_datas(self):
        print(self.datas[10])
        print(f"len(self.datas)={len(self.datas)}")

class DataReader(object):
    def read_pkl(self, path):
        with open(path, "rb") as f:
            # 加载数据（返回的是原序列化的 Python 对象）
            data = pickle.load(f)
        
        # 查看数据类型
        print(f"数据类型：{type(data)}")
        # print(f"数据内容：{data}")
        for idx in range(len(data)):
            self.draw_gt_pred(data[idx][2], data[idx][1])

    def draw_gt_pred(self, path, gt):
        # -------------------------- 2. 设置图片保存路径 --------------------------
        save_dir = path + "/gt"  # 保存图片的目录名
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)  # 如果目录不存在，创建目录
        
        # -------------------------- 3. 按列绘图并保存 --------------------------
        # 遍历每一列（共36列，索引从0到35）
        a = np.array(gt)
        for col_idx in range(a.shape[1]):
            # 获取第col_idx列的a和b数据
            a_col = a[:, col_idx]
        
            # 创建画布（可设置大小，如figsize=(8, 6)）
            plt.figure(figsize=(8, 6))
        
            # 绘制折线图：a列数据（蓝色，带标记）、b列数据（红色，带标记）
            plt.plot(a_col, label='gt', color='blue', marker='o', markersize=4, linestyle='-')
        
            # 添加图表元素
            plt.title(f'Column {col_idx + 1} Data Comparison', fontsize=14)  # 标题（列号从1开始）
            plt.xlabel('Row Index', fontsize=12)  # x轴标签（行索引，0-31）
            plt.ylabel('Value', fontsize=12)      # y轴标签（数据值）
            plt.legend(loc='best')                # 图例（自动最优位置）
            plt.grid(True, alpha=0.3)            # 网格（透明度0.3，更美观）
        
            # 保存图片：指定路径+文件名（如column_1.png），dpi=300保证清晰度，bbox_inches='tight'防止标题被裁剪
            save_path = os.path.join(save_dir, f'column_{col_idx + 1}.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
            # 关闭画布（释放内存，避免多图绘制时内存泄漏）
            plt.close()
        
        print(f"所有图片已保存到 {os.path.abspath(save_dir)} 目录中")


if __name__ == "__main__":
    # data_reader = DataReader()
    # data_reader.read_pkl("data/humanmotion/dataframes_list.pkl")
    
    
    data_parser = DataParser(
        # "/mnt/d/Prj/Ubuntu/AI/galaxy/diffusion_policy/data/HumanMotionData_processed", "./VolunteersInformationx.csv", 64, 8
        "/root/zyx/diffusion_policy/data/humanmotion", "./VolunteersInformationx.csv", 64, 64
    )
    data_parser.parse_datas()
    data_parser.dump('data/humanmotion/dataframes_list.pkl')
