# 夏元益-25361038-第三次人工智能编程作业

## 1. 任务拆解与 AI 协作策略
1.先让AI使用pandas读取ICData.csv文件，并截取文件部分数据告知它文件数据格式，提示文件用制表符来作为分隔符。
随后要求他只用pandas库，打印前五行和基本信息，包括行数列数和各列数据类型

2.将任务1剩下三个小部分让AI来处理，严格要求它只能用pandas

3.布置任务2时间分布分析，a任务严格要求用numpy且只能用pandas以及numpy。b任务实现可视化用matplotlib来实现，不能用其它绘图库

4.布置任务3，反复强调不能修改函数名以及参数名等，随后附上该任务要求

5.布置任务4，硬性要求格式输出

6.布置任务5，给定文件创建的格式

7.布置任务6，要求它给我结论说明处留白，方便我后续根据图来填写

注：每个子任务都是分别布置，然后每次布置后都会运行排查报错，并且根据输出结果都会重新回到任务要求人工核查是否符合要求。在一个任务完全符合要求并且可运行后才会布置下一任务


## 2. 核心 Prompt 迭代记录
（展示一次你修改 Prompt 让 AI 代码从'不符合要求'变成'符合规范'的迭代过程）

初代 Prompt：

使用 seaborn 的barplot 对函数返回的结果（取均值最高的前15条线路）进行可视化，要求：

1.需要用误差棒来显示标准差

2.颜色使用要求使用seaborn palette

3.包含中文标题、x/y 轴中文标签，x 轴范围从 0 起始

AI 生成的问题：主要是生成的是竖直的条形图而不是水平的

优化后的 Prompt：

使用 seaborn 的barplot 对函数返回的结果（取均值最高的前15条线路）进行可视化，要求：

1.需要用误差棒来显示标准差

2.颜色使用要求使用seaborn palette

3.包含中文标题、x/y 轴中文标签，x 轴范围从 0 起始

4.条形图成水平，纵坐标为线路号，横坐标为平均站数，而误差棒应为水平

## 3. Debug 记录
（记录一次解决报错的过程，例如：时区解析报错 / 热力图中文乱码 / ride_stops=0 导致的结果偏差）

报错现象：

C:\Users\13025\PycharmProjects\PythonProject4\task.py:411: FutureWarning: 

Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `y` variable to `hue` and set `legend=False` for the same effect.

  sns.barplot(

解决过程：

添加hue='线路号'

## 4. 人工代码审查（逐行中文注释）
（贴出任务4 PHF 计算的核心代码，并加上你自己的逐行中文注释）
```python
    def calculate_phf(self):##使用滑动窗口来进行分钟粒度统计
        #以下三种情况是用于排查错误，避免因为一些错误原因运行过程中报错
        if self.df is None:
            print("错误：数据未加载，请先执行任务一")
            return None
        if 'hour' not in self.df.columns:
            print("错误：缺少 'hour' 列，请先执行 parse_time()")
            return None
        if '交易时间_datetime' not in self.df.columns:
            print("错误：缺少 '交易时间_datetime' 列，请先执行 parse_time()")
            return None

        normal_df = self.df[self.df['刷卡类型'] == 0].copy()#筛选刷卡类型为0的记录，这是根据前面要求来进行选择性数据处理
        if len(normal_df) == 0:
            print("错误：无正常刷卡记录")
            return None

        ##首先进行高峰小时识别
        hourly_counts = normal_df.groupby('hour').size()#按照小时整合数据
        peak_hour = hourly_counts.idxmax()#找出高峰小时，即每个小时对应最大值的小时
        peak_hour_count = hourly_counts.max()#记录那个最大的客流数量

        print("\n" + "=" * 60)#这一块属于美观的输出展示
        print("【任务四：高峰小时系数计算】")
        print("=" * 60)
        print(f"高峰小时：{peak_hour:02d}:00 ~ {peak_hour + 1:02d}:00，刷卡量：{peak_hour_count} 次")#输出高峰小时是哪个

        peak_hour_df = normal_df[normal_df['hour'] == peak_hour].copy()#整合高峰小时内的数据
        peak_hour_df['minute_of_hour'] = peak_hour_df['交易时间_datetime'].dt.minute#获取高峰小时内的时间戳（分钟数，从0到60）

        max_5_count = 0##5分钟滑动窗口起始设定
        max_5_start = 0

        for start_min in range(0, 56): #滑动窗口：从0到55分钟（确保窗口完整）一分钟一分钟的滑动，确保能找到比较合理的最大值
            end_min = start_min + 5
            #统计该窗口内的刷卡量
            window_count = len(peak_hour_df[
                                   (peak_hour_df['minute_of_hour'] >= start_min) &
                                   (peak_hour_df['minute_of_hour'] < end_min)
                                   ])

            if window_count > max_5_count:#这是找最大值的过程
                max_5_count = window_count
                max_5_start = start_min

        max_5_end = max_5_start + 5#记录最大值对应区间末尾时间点
        phf5 = peak_hour_count / (12 * max_5_count)#根据给定公式计算PHF5
        print(f"\n最大5分钟刷卡量（{peak_hour:02d}:{max_5_start:02d}~{peak_hour:02d}:{max_5_end:02d}）：{max_5_count} 次")#找到后进行对应格式的输出
        print(f"PHF5 = {peak_hour_count} / (12 × {max_5_count}) = {phf5:.4f}")#展示计算过程和结果

        max_15_count = 0##15分钟滑动窗口起始设定
        max_15_start = 0


        for start_min in range(0, 46):  #滑动窗口：从 0 到 45 分钟（确保窗口完整）
            end_min = start_min + 15
            window_count = len(peak_hour_df[
                                   (peak_hour_df['minute_of_hour'] >= start_min) &
                                   (peak_hour_df['minute_of_hour'] < end_min)
                                   ])

            if window_count > max_15_count:#以下同样是找最大值
                max_15_count = window_count
                max_15_start = start_min

        max_15_end = max_15_start + 15#记录末尾时间
        phf15 = peak_hour_count / (4 * max_15_count)#计算PHF15
        print(f"\n最大15分钟刷卡量（{peak_hour:02d}:{max_15_start:02d}~{peak_hour:02d}:{max_15_end:02d}）：{max_15_count} 次")#找到后进行对应格式输出
        print(f"PHF15 = {peak_hour_count} / (4 × {max_15_count}) = {phf15:.4f}")#输出计算过程和结果

        return {#以下是返回值
            'peak_hour': peak_hour,
            'peak_hour_count': peak_hour_count,
            'max_5_count': max_5_count,
            'max_5_window': f"{peak_hour:02d}:{max_5_start:02d}~{peak_hour:02d}:{max_5_end:02d}",
            'phf5': phf5,
            'max_15_count': max_15_count,
            'max_15_window': f"{peak_hour:02d}:{max_15_start:02d}~{peak_hour:02d}:{max_15_end:02d}",
            'phf15': phf15
        }
# 贴入代码及注释
```