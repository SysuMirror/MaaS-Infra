"""工具集构造：从 1 个到 25 个（含长描述的大集合，模拟真实 agent 的 schema 开销）。"""
SPECS = [
    ("read_file", "读取指定路径的文件内容，支持按行范围截取。", ["path", "start_line", "end_line"]),
    ("write_file", "把内容写入指定路径的文件，覆盖已有内容或创建新文件。", ["path", "content"]),
    ("edit_file", "在文件中把一段旧文本替换为新文本，用于精确修改。", ["path", "old_text", "new_text"]),
    ("list_dir", "列出目录下的文件与子目录，支持通配符过滤。", ["path", "pattern"]),
    ("glob_search", "按 glob 模式在项目中查找文件路径。", ["pattern", "root"]),
    ("grep_search", "在文件内容中按正则表达式搜索，返回匹配行与上下文。", ["regex", "path", "context"]),
    ("run_command", "在受控 shell 中执行一条命令并返回标准输出与错误。", ["command", "cwd", "timeout_s"]),
    ("web_search", "在互联网上搜索关键词，返回摘要与链接列表。", ["query", "max_results"]),
    ("web_fetch", "抓取指定 URL 的网页内容并转换为纯文本。", ["url", "max_chars"]),
    ("sql_query", "对只读数据库执行 SQL 查询并返回结果表格。", ["sql", "database"]),
    ("http_request", "发起一次 HTTP 请求（GET/POST/PUT/DELETE）并返回响应。", ["method", "url", "headers", "body"]),
    ("send_email", "给指定收件人发送邮件，主题与正文均支持 Markdown。", ["to", "subject", "body"]),
    ("create_calendar_event", "在日历中创建新事件，含开始结束时间与参与人。", ["title", "start", "end", "attendees"]),
    ("list_calendar", "查询指定时间范围内的日历事件。", ["start", "end"]),
    ("get_weather", "查询指定城市当前或未来若干天的天气。", ["city", "days", "unit"]),
    ("get_stock_price", "查询股票代码的最新价格与涨跌幅。", ["symbol", "market"]),
    ("translate", "把文本翻译为目标语言，保留原有格式。", ["text", "target_lang", "source_lang"]),
    ("summarize", "对长文本生成指定长度的摘要。", ["text", "max_words", "style"]),
    ("extract_pdf", "从 PDF 文件中提取文本与表格。", ["path", "pages"]),
    ("ocr_image", "对图片执行 OCR，返回识别到的文本与坐标。", ["path", "lang"]),
    ("create_ticket", "在工单系统中创建一条新工单。", ["title", "description", "priority", "labels"]),
    ("update_ticket", "更新工单的状态、负责人或补充说明。", ["ticket_id", "status", "assignee", "comment"]),
    ("query_logs", "在日志系统中按条件检索日志条目。", ["service", "level", "since", "keyword"]),
    ("deploy_service", "把指定服务部署到目标环境，返回部署单号。", ["service", "env", "version", "strategy"]),
    ("rollback_service", "把服务回滚到上一个稳定版本。", ["service", "env", "to_version"]),
]

VERBOSE_SUFFIX = (
    " 调用前请确认参数完整且符合类型要求；若目标不存在会返回结构化错误，"
    "错误包含错误码、可读信息与建议的修复动作。该操作会记录审计日志，"
    "包含调用者身份、时间戳与完整参数，请勿在参数中携带敏感凭据。"
)


def make_tools(n, verbose=False):
    tools = []
    for name, desc, params in SPECS[:n]:
        prop = {p: {"type": "string", "description": f"{p} 参数"} for p in params}
        tools.append({"type": "function", "function": {
            "name": name,
            "description": desc + (VERBOSE_SUFFIX if verbose else ""),
            "parameters": {"type": "object", "properties": prop,
                           "required": params[:1]}}})
    return tools


TOOL_ASK = "请调用合适的工具完成任务：读取 /etc/hosts 的内容，然后查一下杭州现在的天气。"
