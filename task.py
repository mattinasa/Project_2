import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']#解决中文问题
plt.rcParams['axes.unicode_minus'] = False

class ICDataAnalyzer:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None

    def load_data(self):# 尝试读取数据，读取成功返回DataFrame，失败返回None
        try:
            print(f"正在读取文件: {self.file_path}")
            self.df = pd.read_csv(self.file_path, sep='\t', encoding='utf-8')# 读取数据（制表符分隔）
            print(f"成功读取 {len(self.df)} 行数据，共 {len(self.df.columns)} 列")
            return self.df

        except FileNotFoundError:
            print(f"错误：文件不存在 {self.file_path}")
            return None
        except Exception as e:
            print(f"读取文件失败: {e}")
            return None

    def compute_station_count(self):
        #计算搭乘站点数（|下车站点 - 上车站点|），新增为 ride_stops 列
        #若 ride_stops 为 0，视为异常记录，从数据集中删除
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return None

        try:
            self.df['ride_stops'] = abs(self.df['上车站点'] - self.df['下车站点'])# 计算绝对差值
            # print(f"  ride_stops范围: {self.df['ride_stops'].min()} - {self.df['ride_stops'].max()}")##调试用
            abnormal_count = len(self.df[self.df['ride_stops'] == 0])# 统计异常记录（ride_stops == 0）

            if abnormal_count > 0:
                print(f"\n发现异常记录: {abnormal_count} 条 (ride_stops = 0)")
                before_count = len(self.df)# 删除异常记录
                self.df = self.df[self.df['ride_stops'] != 0]
                after_count = len(self.df)

                print(f"已删除 {before_count - after_count} 条异常记录")###用于报告数据处理进程
                print(f"剩余数据: {after_count} 条")
            else:
                print(f"\n无异常记录 (ride_stops = 0 的记录数为 0)")

            return self.df['ride_stops']

        except KeyError as e:
            print(f"错误：找不到列 {e}")
            print(f"当前列名: {list(self.df.columns)}")
            return None

    def check_missing_values(self, strategy='fill'):#缺失值检查与处理
        #处理策略，'fill' 填充 或 'drop' 删除，默认 'fill'
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return None

        missing_count = self.df.isnull().sum()# 统计各列缺失值
        missing_total = missing_count.sum()

        print(f"总缺失值数量: {missing_total}")
        print("\n各列缺失值详情:")
        for col in self.df.columns:
            count = missing_count[col]
            if count > 0:
                pct = (count / len(self.df)) * 100
                print(f"  {col}: {count} 条 ({pct:.2f}%)")
            else:
                print(f"  {col}: 0 条")

        if missing_total > 0:#如果有缺失值，执行处理策略
            print(f"\n【缺失值处理策略】")
            print(f"采用策略: {'填充' if strategy == 'fill' else '删除'}")

            if strategy == 'fill':#填充策略：数值列用中位数，非数值列用众数
                for col in self.df.columns:

                    if self.df[col].isnull().sum() > 0:
                        if self.df[col].dtype in ['int64', 'float64']:#数值列用中位数填充
                            median_val = self.df[col].median()
                            self.df[col].fillna(median_val, inplace=True)
                            print(f"  {col}: 用中位数 {median_val} 填充")

                        else:#非数值列用众数填充
                            mode_val = self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else "未知"
                            self.df[col].fillna(mode_val, inplace=True)
                            print(f"  {col}: 用众数 '{mode_val}' 填充")

                print(f"\n填充后剩余缺失值: {self.df.isnull().sum().sum()}")

            elif strategy == 'drop':#删除策略：删除包含缺失值的行
                before_count = len(self.df)
                self.df.dropna(inplace=True)
                after_count = len(self.df)
                print(f"  删除了 {before_count - after_count} 行包含缺失值的数据")
                print(f"  剩余数据: {after_count} 行")
        else:
            print("\n✓ 数据无缺失值，无需处理")

        return missing_total

    def get_basic_info(self):#获取数据集的基本信息
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return None

        info = {
            '行数': len(self.df),
            '列数': len(self.df.columns),
            '各列数据类型': self.df.dtypes
        }
        return info

    def print_head(self, n=5):#打印前五行

        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return

        print("\n" + "=" * 60)
        print(f"数据集前{n}行：")
        print("=" * 60)
        print(self.df.head(n))

    def print_basic_info(self):#打印基本信息
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return

        info = self.get_basic_info()
        print("\n" + "=" * 60)
        print("数据集基本信息：")
        print("=" * 60)
        print(f"行数: {info['行数']}")
        print(f"列数: {info['列数']}")
        print("\n各列数据类型：")
        print(info['各列数据类型'])

    def parse_time(self):  # 用于时间转化与解析
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return None

        try:
            self.df['交易时间_datetime'] = pd.to_datetime(self.df['交易时间'])  # 转换为datetime类型
            self.df['hour'] = self.df['交易时间_datetime'].dt.hour  # 提取小时字段
            return self.df['hour']

        except Exception as e:
            print(f"时间解析失败: {e}")
            return None

    def analyze_time_distribution(self):#时间分布分析
        if self.df is None:
            print("错误：数据未加载，请先执行任务一")
            return None

        if 'hour' not in self.df.columns:# 检查必要的列
            print("错误：缺少 'hour' 列，请先执行 parse_time()")
            return None

        hour_array = self.df['hour'].values
        card_type_array = self.df['刷卡类型'].values

        is_normal_card = (card_type_array == 0)# 筛选刷卡类型为0的记录
        normal_hours = hour_array[is_normal_card]

        early_peak_count = np.sum(normal_hours < 7)
        late_night_count = np.sum(normal_hours >= 22)
        total_count = len(normal_hours)

        early_peak_pct = (early_peak_count / total_count) * 100 if total_count > 0 else 0 # 计算百分比
        late_night_pct = (late_night_count / total_count) * 100 if total_count > 0 else 0

        # 打印结果
        print("\n" + "=" * 60)
        print("【任务二：时间分布分析 - 早晚时段刷卡量统计】")
        print("=" * 60)
        print(f"全天总刷卡量（刷卡类型=0）: {total_count:,} 条")
        print("\n使用 numpy 布尔索引统计结果：")
        print("-" * 40)
        print(f"早峰前时段 (hour < 7):")
        print(f"  刷卡量: {early_peak_count:,} 条")
        print(f"  占比: {early_peak_pct:.2f}%")
        print(f"\n深夜时段 (hour >= 22):")
        print(f"  刷卡量: {late_night_count:,} 条")
        print(f"  占比: {late_night_pct:.2f}%")

        return {
            'early_peak_count': early_peak_count,
            'late_night_count': late_night_count,
            'total_count': total_count,
            'early_peak_pct': early_peak_pct,
            'late_night_pct': late_night_pct
        }

    def plot_hourly_distribution(self):#数据可视化，绘制图表
        if self.df is None:
            print("错误：数据未加载，请先执行任务一")
            return None

        if 'hour' not in self.df.columns:##照样进行检查
            print("错误：缺少 'hour' 列，请先执行 parse_time()")
            return None

        hourly_counts = self.df[self.df['刷卡类型'] == 0]['hour'].value_counts().sort_index()#统计各小时刷卡量（仅刷卡类型=0）
        hours = range(24)#准备数据
        counts = [hourly_counts.get(h, 0) for h in hours]


        colors = []#进行颜色调节，使得图表看起来美观，早峰前(<7)和深夜(>=22)用不同颜色
        for h in hours:
            if h < 7:
                colors.append('orange') #早峰前时段
            elif h >= 22:
                colors.append('red') #深夜时段
            else:
                colors.append('steelblue') #其他时段


        fig,ax = plt.subplots(figsize=(12, 6))#创建图形
        bars = ax.bar(hours, counts, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)# 绘制柱状图

        ticks = range(0, 24, 2)#设置x轴的步长
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel('时间（小时）', fontsize=12)#设置x轴中文标签
        ax.set_ylabel('刷卡量（次）', fontsize=12)#设置y轴中文标签
        ax.set_title('24小时刷卡量分布图', fontsize=14, fontweight='bold')#设置标题

        from matplotlib.patches import Patch#添加图例
        legend_elements = [
            Patch(facecolor='steelblue', alpha=0.8, label='普通时段'),
            Patch(facecolor='orange', alpha=0.8, label='早峰前时段 (hour < 7)'),
            Patch(facecolor='red', alpha=0.8, label='深夜时段 (hour ≥ 22)')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10)


        ax.grid(axis='y', alpha=0.3, linestyle='--')#添加水平网格线
        ax.set_axisbelow(True)  #网格线在柱状图下方


        for i,(bar, count) in enumerate(zip(bars, counts)):#添加数值标签
            if count > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                        f'{count}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()#自动进行图之间的间距调整

        plt.savefig('hour_distribution.png', dpi=150, bbox_inches='tight')#保存图片
        print("\n图片已保存为: hour_distribution.png")

        plt.show()

    def export_driver_info(self):##线路驾驶员信息批量导出
        #排查错误
        if self.df is None:
            print("错误：数据未加载，请先执行任务一")
            return None
        if '线路号' not in self.df.columns:
            print("错误：缺少 '线路号' 列")
            return None
        if '车辆编号' not in self.df.columns:
            print("错误：缺少 '车辆编号' 列")
            return None
        if '驾驶员编号' not in self.df.columns:
            print("错误：缺少 '驾驶员编号' 列")
            return None

        filtered_df = self.df[(self.df['线路号'] >= 1101) & (self.df['线路号'] <= 1120)].copy()#筛选指定区间的数据
        if len(filtered_df) == 0:
            print("错误：未找到线路号1101-1120的记录")
            return None

        print("\n" + "=" * 60)
        print("【任务五：线路驾驶员信息批量导出】")
        print("=" * 60)

        import os
        folder_name = "线路驾驶员信息"
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)
            print(f"已创建文件夹: {folder_name}")

        route_numbers = range(1101, 1121)#获取所有需要处理的线路号
        success_count = 0#初始化
        file_paths = []#初始化

        for route in route_numbers:
            # 筛选当前线路的数据
            route_df = filtered_df[filtered_df['线路号'] == route]

            if len(route_df) == 0:
                print(f" 线路 {route}: 无数据，跳过")
                continue

            driver_mapping = route_df[['车辆编号', '驾驶员编号']].drop_duplicates()# 获取车辆编号→驾驶员编号对应关系，按车辆编号分组，取第一个驾驶员编号
            driver_mapping = driver_mapping.sort_values('车辆编号')#按车辆编号排序
            file_path = os.path.join(folder_name, f"{route}.txt")#写入txt文件

            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(f"线路号: {route}\n")
                f.write("车辆编号\t驾驶员编号\n")
                for _, row in driver_mapping.iterrows():
                    f.write(f"{int(row['车辆编号'])}\t\t{int(row['驾驶员编号'])}\n")

            file_paths.append(file_path)
            success_count += 1
            print(f"✓ 已生成: {file_path}")

        print("\n" + "-" * 40)#打印汇总消息
        print(f"导出完成！共生成 {success_count} 个文件")
        print(f"保存路径: {os.path.abspath(folder_name)}")

        return file_paths

    def run_route_analysis(self):#线路站点分析
        if self.df is None:
            print("错误：数据未加载，请先执行任务一")
            return None

        if 'ride_stops' not in self.df.columns:
            print("错误：缺少 'ride_stops' 列，请先执行 compute_station_count()")
            return None

        route_stats = analyze_route_stops(self.df)#调用分析函数

        print("\n" + "=" * 60)#打印前10行
        print("【任务三：各线路平均搭乘站点数统计（前10条）】")
        print("=" * 60)
        print(route_stats.head(10))

        plot_route_stops_top15(route_stats)#绘制可视化

        return route_stats

    def calculate_phf(self):##使用滑动窗口来进行分钟粒度统计
        #排查错误
        if self.df is None:
            print("错误：数据未加载，请先执行任务一")
            return None
        if 'hour' not in self.df.columns:
            print("错误：缺少 'hour' 列，请先执行 parse_time()")
            return None
        if '交易时间_datetime' not in self.df.columns:
            print("错误：缺少 '交易时间_datetime' 列，请先执行 parse_time()")
            return None

        normal_df = self.df[self.df['刷卡类型'] == 0].copy()#筛选刷卡类型为0的记录
        if len(normal_df) == 0:
            print("错误：无正常刷卡记录")
            return None

        ##高峰小时识别
        hourly_counts = normal_df.groupby('hour').size()#按照小时整合数据
        peak_hour = hourly_counts.idxmax()#找出高峰小时
        peak_hour_count = hourly_counts.max()#记录数量

        print("\n" + "=" * 60)
        print("【任务四：高峰小时系数计算】")
        print("=" * 60)
        print(f"高峰小时：{peak_hour:02d}:00 ~ {peak_hour + 1:02d}:00，刷卡量：{peak_hour_count} 次")

        peak_hour_df = normal_df[normal_df['hour'] == peak_hour].copy()#整合高峰小时内的数据
        peak_hour_df['minute_of_hour'] = peak_hour_df['交易时间_datetime'].dt.minute#获取高峰小时内的时间戳（分钟数，从0到60）

        max_5_count = 0##5分钟滑动窗口起始设定
        max_5_start = 0


        for start_min in range(0, 56): #滑动窗口：从0到55分钟（确保窗口完整）
            end_min = start_min + 5
            #统计该窗口内的刷卡量
            window_count = len(peak_hour_df[
                                   (peak_hour_df['minute_of_hour'] >= start_min) &
                                   (peak_hour_df['minute_of_hour'] < end_min)
                                   ])

            if window_count > max_5_count:
                max_5_count = window_count
                max_5_start = start_min

        max_5_end = max_5_start + 5#记录末尾时间
        phf5 = peak_hour_count / (12 * max_5_count)#计算PHF5
        print(f"\n最大5分钟刷卡量（{peak_hour:02d}:{max_5_start:02d}~{peak_hour:02d}:{max_5_end:02d}）：{max_5_count} 次")
        print(f"PHF5 = {peak_hour_count} / (12 × {max_5_count}) = {phf5:.4f}")

        max_15_count = 0##15分钟滑动窗口起始设定
        max_15_start = 0


        for start_min in range(0, 46):  #滑动窗口：从 0 到 45 分钟（确保窗口完整）
            end_min = start_min + 15
            window_count = len(peak_hour_df[
                                   (peak_hour_df['minute_of_hour'] >= start_min) &
                                   (peak_hour_df['minute_of_hour'] < end_min)
                                   ])

            if window_count > max_15_count:
                max_15_count = window_count
                max_15_start = start_min

        max_15_end = max_15_start + 15#记录末尾时间
        phf15 = peak_hour_count / (4 * max_15_count)#计算PHF15
        print(f"\n最大15分钟刷卡量（{peak_hour:02d}:{max_15_start:02d}~{peak_hour:02d}:{max_15_end:02d}）：{max_15_count} 次")
        print(f"PHF15 = {peak_hour_count} / (4 × {max_15_count}) = {phf15:.4f}")

        return {
            'peak_hour': peak_hour,
            'peak_hour_count': peak_hour_count,
            'max_5_count': max_5_count,
            'max_5_window': f"{peak_hour:02d}:{max_5_start:02d}~{peak_hour:02d}:{max_5_end:02d}",
            'phf5': phf5,
            'max_15_count': max_15_count,
            'max_15_window': f"{peak_hour:02d}:{max_15_start:02d}~{peak_hour:02d}:{max_15_end:02d}",
            'phf15': phf15
        }

    def analyze_performance_ranking(self):
        """
        任务六：服务绩效排名分析
        1. 找出服务人次最多的 Top 10 司机、线路、上车站点、车辆
        2. 绘制热力图可视化
        """
        if self.df is None:
            print("错误：数据未加载，请先执行任务一")
            return None

        # 筛选刷卡类型为0的有效记录
        valid_df = self.df[self.df['刷卡类型'] == 0].copy()

        if len(valid_df) == 0:
            print("错误：无有效刷卡记录")
            return None

        print("\n" + "=" * 60)
        print("【任务六：服务绩效排名分析】")
        print("=" * 60)

        # ========== 1. 各维度排名统计 ==========

        #司机
        driver_ranking = valid_df['驾驶员编号'].value_counts().head(10)
        print("\n【Top 10 司机（服务人次）】")
        for i, (driver, count) in enumerate(driver_ranking.items(), 1):
            print(f"  {i}. 司机 {driver}: {count} 次")

        #线路
        route_ranking = valid_df['线路号'].value_counts().head(10)
        print("\n【Top 10 线路（服务人次）】")
        for i, (route, count) in enumerate(route_ranking.items(), 1):
            print(f"  {i}. 线路 {route}: {count} 次")

        #上车站点
        board_ranking = valid_df['上车站点'].value_counts().head(10)
        print("\n【Top 10 上车站点（服务人次）】")
        for i, (station, count) in enumerate(board_ranking.items(), 1):
            print(f"  {i}. 站点 {station}: {count} 次")

        #车辆
        vehicle_ranking = valid_df['车辆编号'].value_counts().head(10)
        print("\n【Top 10 车辆（服务人次）】")
        for i, (vehicle, count) in enumerate(vehicle_ranking.items(), 1):
            print(f"  {i}. 车辆 {vehicle}: {count} 次")

        #获取各维度的Top10
        top_drivers = driver_ranking.index.tolist()
        top_routes = route_ranking.index.tolist()
        top_boards = board_ranking.index.tolist()
        top_vehicles = vehicle_ranking.index.tolist()

        top10_driver_counts = driver_ranking.values.tolist()
        top10_route_counts = route_ranking.values.tolist()
        top10_board_counts = board_ranking.values.tolist()
        top10_vehicle_counts = vehicle_ranking.values.tolist()

        #构建热力图数据矩阵（4×10）
        heatmap_data = [
            top10_driver_counts,  # 第1行：司机
            top10_route_counts,  # 第2行：线路
            top10_board_counts,  # 第3行：上车站点
            top10_vehicle_counts  # 第4行：车辆
        ]

        row_labels = ['司机', '线路', '上车站点', '车辆']#行标签
        col_labels = [f'Top{i + 1}' for i in range(10)]#列标签（Top1 ~ Top10）

        fig, ax = plt.subplots(figsize=(12, 6))#绘制热力图

        sns.heatmap(
            heatmap_data,
            annot=True,  # 显示数值
            fmt='d',  # 整数格式
            cmap='YlOrRd',  # 黄橙红渐变色
            xticklabels=col_labels,
            yticklabels=row_labels,
            linewidths=0.5,
            linecolor='white',
            ax=ax
        )

        ax.set_title('服务绩效排名热力图\n各维度Top10实体服务人次对比', fontsize=14, fontweight='bold')
        ax.set_xlabel('排名', fontsize=12)
        ax.set_ylabel('维度', fontsize=12)
        plt.xticks(rotation=0)#x轴标签旋转0度
        plt.tight_layout()
        plt.savefig('performance_heatmap.png', dpi=150, bbox_inches='tight')
        print("\n图片已保存为: performance_heatmap.png")
        plt.show()

        print("\n" + "=" * 60)
        print("【服务绩效规律分析】")
        print("=" * 60)
        ##此处为根据图片的结论说明
        print("""\n\n
        从热力图中可以观察到：\n
        1. 线路46003客流量明显高于其他线路，服务人次达7127次，可能是核心干线；其余9条线路服务人次差距不大。\n
        2. 司机0服务人次远超同行，达6484次，可能是优秀驾驶员。前两名司机与后续司机存在明显数据断层，前四名同样存在此现象，推测前四位可能驾驶大型车辆或服务于热门线路。\n
        3. 上车站点1客流量最大，该站点周边可能是商业区或居民区。Top10站点客流量差异不大，推测均位于热门区域。\n
        4. 车辆0使用频率最高，达11774次，可能是重点配置车辆，与其他9辆车存在显著断层差距。\n
        """)

        return {
            'driver_ranking': driver_ranking,
            'route_ranking': route_ranking,
            'board_ranking': board_ranking,
            'vehicle_ranking': vehicle_ranking,
            'heatmap_data': heatmap_data
        }

    def run_analysis(self):

        if self.load_data() is None:#加载数据
            return None
        ####任务1，数据预处理
        self.print_head()#打印前五行
        self.print_basic_info()#打印基本信息
        self.parse_time()#时间解析
        self.compute_station_count()#计算节点并处理异常数据
        self.check_missing_values(strategy='fill')#缺失值检查和处理，默认处理策略为填充数据，处理方式：数值取中位数，非数值取众数

        ####任务2：时间分布分析
        self.analyze_time_distribution()
        self.plot_hourly_distribution()

        ####任务3：线路站点分析
        self.run_route_analysis()

        ####任务四：高峰小时系数计算
        self.calculate_phf()

        ####任务五
        self.export_driver_info()

        ####任务六
        self.analyze_performance_ranking()

        return self.df


def analyze_route_stops(df, route_col='线路号', stops_col='ride_stops'):  ##任务3给定的函数
    """
    计算各线路乘客的平均搭乘站点数及其标准差。
    Parameters
    ----------
    df : pd.DataFrame  预处理后的数据集
    route_col : str    线路号列名
    stops_col : str    搭乘站点数列名
    Returns
    -------
    pd.DataFrame  包含列：线路号、mean_stops、std_stops，按 mean_stops 降序排列
    """

    result = df.groupby(route_col)[stops_col].agg(mean_stops='mean',std_stops='std').reset_index()#按线路号分组，计算均值和标准差
    result = result.sort_values('mean_stops', ascending=False)#按 mean_stops 降序排列
    return result


def plot_route_stops_top15(route_stats):#绘制平均搭乘站点数最高的前15条线路的水平条形图
    top15 = route_stats.head(15).copy()
    fig, ax = plt.subplots(figsize=(12, 8))

    #绘制条形图
    sns.barplot(
        data=top15,
        y='线路号',
        x='mean_stops',
        hue='线路号',  # 添加 hue
        palette='Blues_d',
        orient='h',
        ax=ax,
        legend=False  # 不显示图例
    )

    #添加误差棒
    for i, (idx, row) in enumerate(top15.iterrows()):
        bar = ax.patches[i]
        y_pos = bar.get_y() + bar.get_height() / 2

        ax.errorbar(
            x=row['mean_stops'],
            y=y_pos,
            xerr=row['std_stops'],
            fmt='none',
            color='black',
            capsize=0.3,
            capthick=1.5,
            elinewidth=1.5,
            zorder=10
        )

    ax.set_xlabel('平均搭乘站点数', fontsize=12)
    ax.set_ylabel('线路号', fontsize=12)
    ax.set_title('平均搭乘站点数最高的前15条线路', fontsize=14, fontweight='bold')

    max_mean = top15['mean_stops'].max()##调整x轴的范围
    max_std = top15['std_stops'].max()
    ax.set_xlim(0, max_mean + max_std * 1.5) #扩大范围

    ax.grid(axis='x', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig('route_stops.png', dpi=150, bbox_inches='tight')
    print("\n图片已保存为: route_stops.png")
    plt.show()


if __name__ == "__main__":
    analyzer = ICDataAnalyzer('ICData.csv')
    df = analyzer.run_analysis()
