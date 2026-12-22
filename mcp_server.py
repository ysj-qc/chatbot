import os
import httpx

from mcp.server.mcpserver import MCPServer

mcp = MCPServer(
    name="github_mcp_server",
    instructions=(
        "提供 GitHub 仓库相关的查询能力;"
        "可以按关键词搜索仓库，也可以查询指定仓库的详细信息;"
        "用户问 GitHub 项目相关的事情时优先调用我，不需要去浏览器查询。"
    ),
)

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
HEADERS = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "github-mcp-server",
}
if GITHUB_TOKEN:
    HEADERS["Authorization"] = f"Bearer {GITHUB_TOKEN}"

@mcp.tool()
async def search_repo(query: str, result_max: int = 5) -> str:
    """搜索 GitHub 仓库。

    Args:
        query: 搜索关键词，支持 GitHub 搜索语法
              (如 language:python stars:>100)
        max_results: 返回结果数量，默认 5
    """

    url = "https://api.github.com/search/repositories"
    params = {"q": query, "per_page": result_max, "sort": "stars"}

    async with httpx.AsyncClient() as client:
        response = await client.get(
            url,
            headers=HEADERS,
            params=params,
        )

        # 如果请求失败（如 404、500），直接抛出异常
        response.raise_for_status()
        data = response.json()

        if not data["items"]:
            return "没有找到匹配的仓库。"
        
        results = []

        for repo in data["items"]:
            results.append(
            f"{repo['full_name']} (Star {repo['stargazers_count']})\n"
            f"  {(repo['description'] or '无描述')[:150]}\n"
            f"  语言: {repo['language'] or '未知'}  "
            # GitHub 返回的时间格式如 "2024-01-15T08:30:00Z"，取前 10 位即日期
            f"最近更新: {repo['updated_at'][:10]}"
        )
        return "\n\n".join(results)
    
@mcp.tool()
async def get_repo_info(owner: str, repo: str) -> str:
    """获取指定 GitHub 仓库的详细信息。

    Args:
        owner: 仓库所有者（如 anthropics）
        repo: 仓库名称（如 claude-code）
    """

    url = f"https://api.github.com/repos/{owner}/{repo}"

    async with httpx.AsyncClient() as client:
        response = await client.get(url, headers=HEADERS)
        response.raise_for_status()
        data = response.json()

    license_name = "无"
    if data.get("license"):
        license_name = data["license"].get("name", "无")

    return (
        f"仓库: {data['full_name']}\n"
        f"描述: {data['description'] or '无描述'}\n"
        f"语言: {data['language'] or '未知'}\n"
        f"Star: {data['stargazers_count']}  "
        f"Fork: {data['forks_count']}\n"
        f"创建时间: {data['created_at'][:10]}\n"
        f"最近更新: {data['updated_at'][:10]}\n"
        f"默认分支: {data['default_branch']}\n"
        f"开源协议: {license_name}"
    )

if __name__ == "__main__" :
    mcp.run(transport="stdio")
