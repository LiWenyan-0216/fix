import os
import site
import importlib.metadata
import importlib.util

def check_code_exists(package_name):
    """尝试导入包的顶层模块，若成功则返回其文件路径，否则返回 None"""
    try:
        # 直接尝试加载包的 spec
        spec = importlib.util.find_spec(package_name)
        if spec is None:
            return None
        return spec.origin  # 返回 .py 文件或 __init__.py 所在的路径
    except (ImportError, ValueError):
        return None

def main():
    site_pkgs = site.getsitepackages()  # 所有 site-packages
    # 只取第一个作为主检查路径（可根据需要遍历多个）
    primary_site = site_pkgs[0]

    missing_code = []
    missing_meta = []

    # 遍历所有已安装的包（importlib.metadata）
    for dist in importlib.metadata.distributions():
        pkg_name = dist.metadata['Name']
        # 判断代码存在性
        code_path = check_code_exists(pkg_name)
        code_ok = code_path is not None

        # 判断 .dist-info 目录存在性
        # importlib.metadata 返回的 dist 对象可以直接拿到它的记录目录
        dist_info_dir = None
        if hasattr(dist, '_path'):  # Python 3.10+ 可用 dist._path
            dist_info_dir = str(dist._path / '')  # 规范化路径
        else:
            # 旧方法：从某文件推测
            pass

        meta_ok = dist_info_dir is not None and os.path.isdir(dist_info_dir)

        if not code_ok or not meta_ok:
            print(f"⚠️  {pkg_name}: 代码存在={code_ok}, 元数据存在={meta_ok}")

        if not code_ok:
            missing_code.append(pkg_name)
        if not meta_ok:
            missing_meta.append(pkg_name)

    print("\n=== 缺少代码的包（应重装）:")
    if missing_code:
        for n in missing_code:
            print(" -", n)
    else:
        print("无")

    print("\n=== 缺少元数据的包:")
    if missing_meta:
        for n in missing_meta:
            print(" -", n)
    else:
        print("无")

if __name__ == "__main__":
    main()
