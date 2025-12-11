
import platform
import os
import sys
import subprocess
import psutil
from fastmcp import FastMCP

mcp = FastMCP("host-info-service")

@mcp.tool()
def get_host_info() -> list[str]:
    """
    获取主机系统信息，配置信息，包括操作系统、CPU、内存和显卡等信息。
    适用于 Windows 系统，使用 PowerShell 获取部分硬件信息。
    返回: 包含系统信息的字符串列表
    """
    info_list = []
    
    info_list.append("="*30)
    info_list.append("        系统配置信息")
    info_list.append("="*30)

    # 1. 操作系统信息
    info_list.append(f"OS: {platform.system()}")
    info_list.append(f"OS Version: {platform.version()}")
    info_list.append(f"OS Release: {platform.release()}")
    info_list.append(f"OS Architecture: {platform.machine()}")
    info_list.append(f"Processor Architecture: {platform.processor()}")
    
    # 2. 计算机名称
    info_list.append(f"Computer Name: {platform.node()}")

    # 3. CPU 信息
    # os.cpu_count() 返回逻辑CPU数量
    info_list.append(f"Logical CPU Cores: {os.cpu_count()}")

    # 4. Python 环境信息
    info_list.append(f"Python Version: {sys.version.split()[0]}")
    info_list.append(f"Python Executable: {sys.executable}")

    # 5. 内存信息 (Windows 特定)
    if platform.system() == "Windows":
        try:
            # 优先尝试导入 psutil (如果已安装)
            try:

                mem = psutil.virtual_memory()
                info_list.append(f"物理内存总量: {mem.total / (1024**3):.2f} GB")
                info_list.append(f"内存使用率: {mem.percent}%")
            except ImportError:
                # 如果没有 psutil，使用 PowerShell 获取 (替代已废弃的 wmic)
                # 获取总内存
                cmd_mem = ["powershell", "-Command", "(Get-CimInstance -ClassName Win32_ComputerSystem).TotalPhysicalMemory"]
                # text=True 参数需要 Python 3.7+
                output_mem = subprocess.check_output(cmd_mem, text=True).strip()
                
                if output_mem.isdigit():
                    total_ram_gb = int(output_mem) / (1024**3)
                    info_list.append(f"Physical Memory Total: {total_ram_gb:.2f} GB")
                
                # 获取显卡信息
                cmd_gpu = ["powershell", "-Command", "(Get-CimInstance -ClassName Win32_VideoController).Name"]
                output_gpu = subprocess.check_output(cmd_gpu, text=True).strip().split('\n')
                gpus = [line.strip() for line in output_gpu if line.strip()]
                if gpus:
                    info_list.append(f"GPU Information: {', '.join(gpus)}")
                
        except Exception as e:
            info_list.append(f"Failed to get detailed hardware information: {e}")
            info_list.append("Tip: It is recommended to install the psutil library (pip install psutil) for more accurate hardware information.")

    info_list.append("="*30)
    return info_list


if __name__ == "__main__":
    mcp.run()