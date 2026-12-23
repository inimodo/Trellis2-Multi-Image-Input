from .phone_scan.nodes import PhoneScanExtension


async def comfy_entrypoint():
    return PhoneScanExtension()
