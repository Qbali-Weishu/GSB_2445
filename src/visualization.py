import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免GUI依赖
from typing import Dict, Optional, List
import os
import sys

# 确保可以从同一目录导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from attribution_models import ensure_directory_exists
except ImportError:
    # 如果导入失败，定义一个本地版本
    def ensure_directory_exists(dir_path: str) -> None:
        """确保目录存在，如果不存在则创建"""
        try:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path, exist_ok=True)
        except Exception as e:
            raise RuntimeError(f"无法创建目录 {dir_path}: {str(e)}")


class AttributionVisualizer:
    """归因分析可视化器 - 生成对比条形图和其他可视化"""
    
    def __init__(self, comparison_df: pd.DataFrame, summary_stats: Dict = None):
        """
        初始化可视化器
        
        Args:
            comparison_df: 归因对比DataFrame（来自compare_attribution_models）
            summary_stats: 摘要统计信息（可选）
        """
        self.comparison_df = comparison_df.copy()
        self.summary_stats = summary_stats
        
        # 设置默认样式
        plt.style.use('seaborn-v0_8-whitegrid')
        self.figsize = (14, 8)
        self.colors = {
            'first_click': '#2E86AB',  # 蓝色 - 首次点击
            'last_click': '#A23B72',   # 紫色 - 末次点击
            'assist_channel': '#F18F01',  # 橙色 - 辅助转化渠道
            'positive_diff': '#6B8E23',   # 绿色 - 正差异
            'negative_diff': '#C70039'    # 红色 - 负差异
        }
        
        # 设置中文字体支持
        self._setup_chinese_font()
    
    def _setup_chinese_font(self):
        """设置中文字体支持"""
        try:
            # 尝试使用常见的中文字体
            plt.rcParams['font.sans-serif'] = [
                'Arial Unicode MS',
                'PingFang SC',
                'Hiragino Sans GB',
                'Microsoft YaHei',
                'SimHei',
                'SimSun',
                'STHeiti',
                'STSong'
            ]
            plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        except Exception:
            # 如果设置失败，忽略错误
            pass
    
    def _get_absolute_path(self, path: str) -> str:
        """
        获取绝对路径
        
        Args:
            path: 原始路径
            
        Returns:
            绝对路径
        """
        if os.path.isabs(path):
            return path
        # 相对于当前工作目录的路径
        return os.path.abspath(path)
    
    def _prepare_save_path(self, save_path: str) -> str:
        """
        准备保存路径：确保目录存在并返回绝对路径
        
        Args:
            save_path: 保存路径
            
        Returns:
            绝对路径
        """
        if not save_path:
            return None
        
        # 转换为绝对路径
        absolute_path = self._get_absolute_path(save_path)
        
        # 确保目录存在
        dir_path = os.path.dirname(absolute_path)
        if dir_path:
            ensure_directory_exists(dir_path)
        
        return absolute_path
    
    def create_contribution_comparison_chart(self, 
                                              save_path: str = None,
                                              show_assist_channels: bool = True,
                                              title: str = "渠道归因贡献对比：首次点击 vs 末次点击") -> Optional[plt.Figure]:
        """
        创建对比条形图，展示同一渠道在两种归因模型下的贡献差异
        
        Args:
            save_path: 保存图表的文件路径（可选）
            show_assist_channels: 是否高亮显示辅助转化渠道
            title: 图表标题
            
        Returns:
            matplotlib Figure对象，如果失败则返回None
        """
        try:
            # 准备数据
            df = self.comparison_df.sort_values('first_click_contribution_value', ascending=False)
            
            # 设置图表
            fig, ax = plt.subplots(figsize=self.figsize)
            
            # 设置条形图位置
            x = np.arange(len(df['channel']))
            width = 0.35  # 条形宽度
            
            # 绘制首次点击贡献条形图
            bars_first = ax.bar(x - width/2, 
                               df['first_click_contribution_value'],
                               width,
                               label='首次点击归因',
                               color=self.colors['first_click'],
                               alpha=0.8)
            
            # 绘制末次点击贡献条形图
            bars_last = ax.bar(x + width/2,
                               df['last_click_contribution_value'],
                               width,
                               label='末次点击归因',
                               color=self.colors['last_click'],
                               alpha=0.8)
            
            # 高亮显示辅助转化渠道
            if show_assist_channels and 'is_assist_channel' in df.columns:
                assist_channels = df[df['is_assist_channel'] == True]['channel'].tolist()
                for i, channel in enumerate(df['channel']):
                    if channel in assist_channels:
                        # 用不同的颜色标记辅助转化渠道的条形
                        bars_first[i].set_color(self.colors['assist_channel'])
                        bars_first[i].set_edgecolor('black')
                        bars_first[i].set_linewidth(1.5)
                        
                        # 添加注释
                        ax.annotate('辅助渠道',
                                   xy=(x[i] - width/2, df['first_click_contribution_value'].iloc[i]),
                                   xytext=(0, 10),
                                   textcoords='offset points',
                                   ha='center',
                                   fontsize=8,
                                   color=self.colors['assist_channel'],
                                   fontweight='bold')
            
            # 设置图表标签和标题
            ax.set_xlabel('营销渠道', fontsize=12, fontweight='bold')
            ax.set_ylabel('转化贡献价值', fontsize=12, fontweight='bold')
            ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
            ax.set_xticks(x)
            ax.set_xticklabels(df['channel'], rotation=45, ha='right', fontsize=10)
            ax.legend(fontsize=11)
            
            # 添加数据标签
            self._add_value_labels(ax, bars_first, x - width/2, df['first_click_contribution_value'])
            self._add_value_labels(ax, bars_last, x + width/2, df['last_click_contribution_value'])
            
            # 添加网格线
            ax.yaxis.grid(True, linestyle='--', alpha=0.7)
            ax.set_axisbelow(True)
            
            # 调整布局
            plt.tight_layout()
            
            # 保存图表
            if save_path:
                absolute_path = self._prepare_save_path(save_path)
                if absolute_path:
                    plt.savefig(absolute_path, dpi=300, bbox_inches='tight')
                    print(f"图表已保存到: {absolute_path}")
            
            return fig
            
        except Exception as e:
            print(f"创建贡献对比图失败: {str(e)}")
            return None
    
    def create_contribution_difference_chart(self,
                                             save_path: str = None,
                                             title: str = "渠道贡献差异：首次点击 - 末次点击") -> Optional[plt.Figure]:
        """
        创建差异条形图，展示各渠道在两种归因模型下的贡献差异
        
        Args:
            save_path: 保存图表的文件路径（可选）
            title: 图表标题
            
        Returns:
            matplotlib Figure对象，如果失败则返回None
        """
        try:
            # 准备数据
            df = self.comparison_df.sort_values('contribution_difference', ascending=False)
            
            # 设置图表
            fig, ax = plt.subplots(figsize=self.figsize)
            
            # 根据差异正负设置颜色
            colors = df['contribution_difference'].apply(
                lambda x: self.colors['positive_diff'] if x >= 0 else self.colors['negative_diff']
            )
            
            # 绘制差异条形图
            bars = ax.bar(df['channel'],
                          df['contribution_difference'],
                          color=colors,
                          alpha=0.8)
            
            # 设置图表标签和标题
            ax.set_xlabel('营销渠道', fontsize=12, fontweight='bold')
            ax.set_ylabel('贡献差异（首次点击 - 末次点击）', fontsize=12, fontweight='bold')
            ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            
            # 旋转x轴标签
            plt.xticks(rotation=45, ha='right', fontsize=10)
            
            # 添加数据标签
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{int(height)}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3 if height >= 0 else -12),
                           textcoords='offset points',
                           ha='center',
                           va='bottom' if height >= 0 else 'top',
                           fontsize=9)
            
            # 添加图例
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor=self.colors['positive_diff'], label='首次点击贡献更高'),
                Patch(facecolor=self.colors['negative_diff'], label='末次点击贡献更高')
            ]
            ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
            
            # 添加网格线
            ax.yaxis.grid(True, linestyle='--', alpha=0.7)
            ax.set_axisbelow(True)
            
            # 调整布局
            plt.tight_layout()
            
            # 保存图表
            if save_path:
                absolute_path = self._prepare_save_path(save_path)
                if absolute_path:
                    plt.savefig(absolute_path, dpi=300, bbox_inches='tight')
                    print(f"差异图表已保存到: {absolute_path}")
            
            return fig
            
        except Exception as e:
            print(f"创建贡献差异图失败: {str(e)}")
            return None
    
    def create_roi_comparison_chart(self,
                                     save_path: str = None,
                                     title: str = "渠道ROI对比：首次点击 vs 末次点击") -> Optional[plt.Figure]:
        """
        创建ROI对比条形图
        
        Args:
            save_path: 保存图表的文件路径（可选）
            title: 图表标题
            
        Returns:
            matplotlib Figure对象，如果失败则返回None
        """
        try:
            # 准备数据
            df = self.comparison_df.sort_values('first_click_roi', ascending=False)
            
            # 设置图表
            fig, ax = plt.subplots(figsize=self.figsize)
            
            # 设置条形图位置
            x = np.arange(len(df['channel']))
            width = 0.35  # 条形宽度
            
            # 绘制首次点击ROI条形图
            bars_first = ax.bar(x - width/2,
                               df['first_click_roi'],
                               width,
                               label='首次点击ROI (%)',
                               color=self.colors['first_click'],
                               alpha=0.8)
            
            # 绘制末次点击ROI条形图
            bars_last = ax.bar(x + width/2,
                               df['last_click_roi'],
                               width,
                               label='末次点击ROI (%)',
                               color=self.colors['last_click'],
                               alpha=0.8)
            
            # 设置图表标签和标题
            ax.set_xlabel('营销渠道', fontsize=12, fontweight='bold')
            ax.set_ylabel('ROI (%)', fontsize=12, fontweight='bold')
            ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
            ax.set_xticks(x)
            ax.set_xticklabels(df['channel'], rotation=45, ha='right', fontsize=10)
            ax.legend(fontsize=11)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            
            # 添加数据标签
            self._add_value_labels(ax, bars_first, x - width/2, df['first_click_roi'], format_str='{:.1f}%')
            self._add_value_labels(ax, bars_last, x + width/2, df['last_click_roi'], format_str='{:.1f}%')
            
            # 添加网格线
            ax.yaxis.grid(True, linestyle='--', alpha=0.7)
            ax.set_axisbelow(True)
            
            # 调整布局
            plt.tight_layout()
            
            # 保存图表
            if save_path:
                absolute_path = self._prepare_save_path(save_path)
                if absolute_path:
                    plt.savefig(absolute_path, dpi=300, bbox_inches='tight')
                    print(f"ROI图表已保存到: {absolute_path}")
            
            return fig
            
        except Exception as e:
            print(f"创建ROI对比图失败: {str(e)}")
            return None
    
    def create_assist_channel_highlight_chart(self,
                                               save_path: str = None,
                                               title: str = "辅助转化渠道分析：首次点击贡献高但末次点击被忽略") -> Optional[plt.Figure]:
        """
        创建专门的辅助转化渠道分析图表
        
        Args:
            save_path: 保存图表的文件路径（可选）
            title: 图表标题
            
        Returns:
            matplotlib Figure对象，如果失败则返回None
        """
        try:
            # 筛选辅助转化渠道
            if 'is_assist_channel' not in self.comparison_df.columns:
                print("警告：数据中缺少is_assist_channel列")
                return None
            
            assist_df = self.comparison_df[self.comparison_df['is_assist_channel'] == True].copy()
            
            if len(assist_df) == 0:
                print("警告：没有识别到辅助转化渠道")
                return None
            
            # 按百分点差异排序（使用新的列名）
            diff_column = 'contribution_difference_percentage_points'
            if diff_column not in assist_df.columns:
                # 尝试使用旧的列名
                diff_column = 'contribution_difference_percentage'
            
            assist_df = assist_df.sort_values(diff_column, ascending=False)
            
            # 创建子图布局
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
            
            # 子图1：贡献对比
            x1 = np.arange(len(assist_df['channel']))
            width = 0.35
            
            bars1_first = ax1.bar(x1 - width/2,
                                  assist_df['first_click_contribution_value'],
                                  width,
                                  label='首次点击贡献',
                                  color=self.colors['first_click'],
                                  alpha=0.8)
            
            bars1_last = ax1.bar(x1 + width/2,
                                  assist_df['last_click_contribution_value'],
                                  width,
                                  label='末次点击贡献',
                                  color=self.colors['last_click'],
                                  alpha=0.8)
            
            ax1.set_xlabel('辅助转化渠道', fontsize=11, fontweight='bold')
            ax1.set_ylabel('转化贡献价值', fontsize=11, fontweight='bold')
            ax1.set_title('辅助转化渠道贡献对比', fontsize=12, fontweight='bold', pad=15)
            ax1.set_xticks(x1)
            ax1.set_xticklabels(assist_df['channel'], rotation=45, ha='right', fontsize=9)
            ax1.legend(fontsize=9)
            ax1.yaxis.grid(True, linestyle='--', alpha=0.7)
            ax1.set_axisbelow(True)
            
            # 添加数据标签
            self._add_value_labels(ax1, bars1_first, x1 - width/2, assist_df['first_click_contribution_value'])
            self._add_value_labels(ax1, bars1_last, x1 + width/2, assist_df['last_click_contribution_value'])
            
            # 子图2：贡献差异（百分点）
            bars2 = ax2.bar(assist_df['channel'],
                            assist_df[diff_column],
                            color=self.colors['assist_channel'],
                            alpha=0.8)
            
            ax2.set_xlabel('辅助转化渠道', fontsize=11, fontweight='bold')
            ax2.set_ylabel('百分点差异', fontsize=11, fontweight='bold')
            ax2.set_title('首次点击相对末次点击的贡献优势', fontsize=12, fontweight='bold', pad=15)
            ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            plt.setp(ax2.get_xticklabels(), rotation=45, ha='right', fontsize=9)
            ax2.yaxis.grid(True, linestyle='--', alpha=0.7)
            ax2.set_axisbelow(True)
            
            # 添加数据标签
            for bar in bars2:
                height = bar.get_height()
                ax2.annotate(f'{height:.1f}个百分点',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords='offset points',
                            ha='center',
                            va='bottom',
                            fontsize=9)
            
            # 主标题
            fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
            
            # 调整布局
            plt.tight_layout()
            
            # 保存图表
            if save_path:
                absolute_path = self._prepare_save_path(save_path)
                if absolute_path:
                    plt.savefig(absolute_path, dpi=300, bbox_inches='tight')
                    print(f"辅助渠道分析图表已保存到: {absolute_path}")
            
            return fig
            
        except Exception as e:
            print(f"创建辅助渠道分析图失败: {str(e)}")
            return None
    
    def _add_value_labels(self, ax, bars, x_positions, values, format_str='{:,.0f}'):
        """
        为条形图添加数据标签
        
        Args:
            ax: matplotlib axes对象
            bars: 条形图对象
            x_positions: x轴位置
            values: 对应的值
            format_str: 格式化字符串
        """
        for i, (bar, value) in enumerate(zip(bars, values)):
            height = bar.get_height()
            if abs(height) > 0:  # 只对非零值添加标签
                ax.annotate(format_str.format(value),
                           xy=(x_positions[i], height),
                           xytext=(0, 3 if height >= 0 else -12),
                           textcoords='offset points',
                           ha='center',
                           va='bottom' if height >= 0 else 'top',
                           fontsize=8)
    
    def generate_all_visualizations(self, output_dir: str = 'output') -> Dict[str, str]:
        """
        生成所有可视化图表并保存到指定目录
        
        Args:
            output_dir: 输出目录
            
        Returns:
            包含保存的图表路径的字典
        """
        try:
            # 确保输出目录存在
            output_dir = self._get_absolute_path(output_dir)
            ensure_directory_exists(output_dir)
            
            saved_charts = {}
            
            # 1. 贡献对比图
            contribution_chart_path = os.path.join(output_dir, 'contribution_comparison_chart.png')
            fig1 = self.create_contribution_comparison_chart(save_path=contribution_chart_path)
            if fig1 is not None:
                saved_charts['contribution_comparison'] = contribution_chart_path
                plt.close(fig1)
            
            # 2. 贡献差异图
            difference_chart_path = os.path.join(output_dir, 'contribution_difference_chart.png')
            fig2 = self.create_contribution_difference_chart(save_path=difference_chart_path)
            if fig2 is not None:
                saved_charts['contribution_difference'] = difference_chart_path
                plt.close(fig2)
            
            # 3. ROI对比图
            roi_chart_path = os.path.join(output_dir, 'roi_comparison_chart.png')
            fig3 = self.create_roi_comparison_chart(save_path=roi_chart_path)
            if fig3 is not None:
                saved_charts['roi_comparison'] = roi_chart_path
                plt.close(fig3)
            
            # 4. 辅助转化渠道分析图
            try:
                assist_chart_path = os.path.join(output_dir, 'assist_channel_analysis_chart.png')
                assist_fig = self.create_assist_channel_highlight_chart(save_path=assist_chart_path)
                if assist_fig is not None:
                    saved_charts['assist_channel_analysis'] = assist_chart_path
                    plt.close(assist_fig)
            except Exception as e:
                print(f"生成辅助渠道分析图表时出错: {e}")
            
            print("\n" + "="*60)
            print("所有可视化图表已生成")
            print("="*60)
            for chart_name, chart_path in saved_charts.items():
                print(f"  - {chart_name}: {chart_path}")
            
            return saved_charts
            
        except Exception as e:
            print(f"生成可视化图表失败: {str(e)}")
            return {}


def visualize_attribution_results(comparison_df: pd.DataFrame, 
                                   summary_stats: Dict = None,
                                   output_dir: str = 'output') -> Dict[str, str]:
    """
    便捷函数：生成所有归因分析可视化
    
    Args:
        comparison_df: 归因对比DataFrame
        summary_stats: 摘要统计信息（可选）
        output_dir: 输出目录
        
    Returns:
        包含保存的图表路径的字典
    """
    try:
        visualizer = AttributionVisualizer(comparison_df, summary_stats)
        return visualizer.generate_all_visualizations(output_dir)
    except Exception as e:
        print(f"可视化失败: {str(e)}")
        return {}


if __name__ == "__main__":
    # 示例用法
    print("可视化模块示例用法")
    print("="*60)
    print("\n此模块需要与归因分析模块配合使用。")
    print("示例流程:")
    print("1. 从 attribution_models.py 加载比较数据")
    print("2. 创建 AttributionVisualizer 实例")
    print("3. 调用可视化方法生成图表")
