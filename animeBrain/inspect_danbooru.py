# ==========================
# 1. 连接并检查下载数据库
# ==========================
import sqlite3
import json
from pathlib import Path
from contextlib import closing
from collections import Counter

db_path = Path("../Test/Gallery/Danbooru/danbooru.sqlite3")
image_dir = Path("E:\\AI\\datasets\\danbooru_images")
if not db_path.is_file():
    raise SystemExit("未找到数据库文件，检查路径")
def open_db():
    uri = db_path.resolve().as_uri() + "?mode=ro"       # 绝对路径转换为uri，指定只读
    db = sqlite3.connect(
        uri,
        uri = True
    )
    db.row_factory = sqlite3.Row                        # 允许通过字段名访问查询结果
    return db
with closing(open_db()) as db:
    rows = db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    print("表明",[row['name'] for row in rows])
    rows = db.execute("PRAGMA table_info(posts)")
    columns = [row["name"] for row in rows]
    print("posts 列名",columns)
    if not {"id","path","metadata"}.issubset(columns):
        raise SystemExit("表结构错误")
    row = db.execute("SELECT COUNT(*) AS n FROM posts").fetchone()
    print("帖子总数",row["n"])
# ==========================
# 2. 解析Danbooru元数据
# ==========================
def split_tags(data,category):
    value = data.get("tag_string_"+category)
    if not isinstance(value,str):
        return None
    return value.split()
def parse_post(row):
    try:
        data = json.loads(row["metadata"])
    except (ValueError,TypeError):
        return None
    if not isinstance(data,dict):
        return None
    return {
        "site":"danbooru",
        "post_id":str(row["id"]),
        "path":row["path"],
        "rating":data.get("rating"),

        "characters":split_tags(data,"character"),
        "works":split_tags(data,"copyright"),
        "general":split_tags(data,"general"),
        "artists":split_tags(data,"artists"),
        "meta":split_tags(data,"meta"),
    }
# ==========================
# 3. 测试解析函数
# ==========================
demo = {
    "id" : 1620,
    "path":"54/1620.jpg",
    "metadata":'''{"id": 1620, "created_at": "2005-06-12T14:10:47.000-04:00", "uploader_id": 1, "score": 13, "source": "http://r-s.sakura.ne.jp/ilp/mw6.jpg", "md5": "dd9740f8da4621f45489fea0d9d85698", "last_comment_bumped_at": null, "rating": "g", "image_width": 640, "image_height": 919, "tag_string": "2girls artist_name blue_skirt breasts brown_eyes brown_hair chevron_(symbol) closed_mouth copyright_name cover cover_page duo feet_out_of_frame from_below furigana glasses green_eyes grey_hair haimura_kiyotaka hair_bobbles hair_ornament index_(toaru_majutsu_no_index) inverted_pentagram kazakiri_hyouka kirigaoka_girls'_academy_school_uniform large_breasts lightning_bolt_symbol looking_at_viewer multiple_girls necktie nonstandard_furigana novel_cover novel_illustration nun nun_headdress official_art one_side_up own_hands_together pentagram pleated_skirt red_necktie rimless_eyewear round_eyewear school_uniform shirt shirt_tucked_in short_sleeves skirt smile summer_uniform toaru_majutsu_no_index toaru_majutsu_no_index:_old_testament white_shirt", "fav_count": 17, "file_ext": "jpg", "last_noted_at": null, "parent_id": null, "has_children": false, "approver_id": null, "tag_count_general": 46, "tag_count_artist": 1, "tag_count_character": 2, "tag_count_copyright": 2, "file_size": 199896, "up_score": 13, "down_score": 0, "is_pending": false, "is_flagged": false, "is_deleted": false, "tag_count": 53, "updated_at": "2026-12-03T08:27:02.428-05:00", "is_banned": false, "pixiv_id": null, "last_commented_at": null, "has_active_children": false, "bit_flags": 0, "tag_count_meta": 2, "has_large": false, "has_visible_children": false, "media_asset": {"id": 1494, "created_at": "2005-06-12T14:10:47.000-04:00", "updated_at": "2023-02-23T03:17:06.744-05:00", "md5": "dd9740f8da4621f45489fea0d9d85698", "file_ext": "jpg", "file_size": 199896, "image_width": 640, "image_height": 919, "duration": null, "status": "active", "file_key": "VUVqPrXCXyxX", "is_public": true, "pixel_hash": "b856cf5bb1d58ee6c98ba8726490cbf1", "variants": [{"type": "180x180", "url": "https://cdn.donmai.us/180x180/dd/97/dd9740f8da4621f45489fea0d9d85698.jpg", "width": 125, "height": 180, "file_ext": "jpg"}, {"type": "360x360", "url": "https://cdn.donmai.us/360x360/dd/97/dd9740f8da4621f45489fea0d9d85698.jpg", "width": 251, "height": 360, "file_ext": "jpg"}, {"type": "720x720", "url": "https://cdn.donmai.us/720x720/dd/97/dd9740f8da4621f45489fea0d9d85698.webp", "width": 501, "height": 720, "file_ext": "webp"}, {"type": "original", "url": "https://cdn.donmai.us/original/dd/97/dd9740f8da4621f45489fea0d9d85698.jpg", "width": 640, "height": 919, "file_ext": "jpg"}]}, "tag_string_general": "2girls artist_name blue_skirt breasts brown_eyes brown_hair chevron_(symbol) closed_mouth copyright_name cover cover_page duo feet_out_of_frame from_below furigana glasses green_eyes grey_hair hair_bobbles hair_ornament inverted_pentagram kirigaoka_girls'_academy_school_uniform large_breasts lightning_bolt_symbol looking_at_viewer multiple_girls necktie nonstandard_furigana novel_cover nun nun_headdress one_side_up own_hands_together pentagram pleated_skirt red_necktie rimless_eyewear round_eyewear school_uniform shirt shirt_tucked_in short_sleeves skirt smile summer_uniform white_shirt", "tag_string_character": "index_(toaru_majutsu_no_index) kazakiri_hyouka", "tag_string_copyright": "toaru_majutsu_no_index toaru_majutsu_no_index:_old_testament", "tag_string_artist": "haimura_kiyotaka", "tag_string_meta": "novel_illustration official_art", "file_url": "https://cdn.donmai.us/original/dd/97/dd9740f8da4621f45489fea0d9d85698.jpg", "large_file_url": "https://cdn.donmai.us/original/dd/97/dd9740f8da4621f45489fea0d9d85698.jpg", "preview_file_url": "https://cdn.donmai.us/180x180/dd/97/dd9740f8da4621f45489fea0d9d85698.jpg"}''',
}
print("模拟记录", parse_post(demo)["characters"])
# ==========================
# 4. 定义第一轮筛选条件
# ==========================
if not image_dir.is_dir():
    raise SystemExit(f"核对图片目录:{image_dir}")
def check_post(post):
    if post is None:
        return "元数据异常"
    if post["rating"] != "g":
        return "非g或评级缺失"
    path = image_dir / (post['path'] or "")
    if path.suffix.lower() not in {
        '.jpg','.jpeg','.png','.webp'
    }:
        return "格式不支持"
    if not path.is_file():
        return "找不到文件"
    return "候选"
# ==========================
# 5. 扫描全部帖子
# ==========================
results = Counter()     # 存放各类筛选结果
roles = Counter()       # 各个角色的出现次数
multi = 0               # 含多个角色标签的贴子数
missing = 0             # 缺少角色字段的候选帖子数
with closing(open_db()) as db:
    for row in db.execute(
        'SELECT id,path,metadata FROM posts'
    ):
        post = parse_post(row)
        result = check_post(post)
        results[result] += 1
        if result != "候选":
            continue
        if post["characters"] is None:
            missing += 1
            continue
        names = set(post["characters"])
        roles.update(names)
        if len(names) >= 2:
            multi +=1
# ==========================
# 6. 输出统计结果
# ==========================
print("分组统计",dict(results))
print("候选帖子",results["候选"])
print("角色字段缺失或异常",missing)
print("含多角色标签",multi)
print("最常见角色标签",roles.most_common(10))
# ==========================
# 7. 统计指定角色
# ==========================
target_characters = [
    "sakurajima_mai",
    "makinohara_shouko",
    "koga_tomoe",
    "misaka_mikoto",
    "shirai_kuroko",
]
print("\n目标角色统计")
for name in target_characters:
    count = roles[name]
    print(f"{name:<25} {count:>6}")
# db = sqlite3.connect(
#     "file:../Test/Gallery/Danbooru/danbooru.sqlite3?mode=ro",
#     uri = True
# )
# db.row_factory = sqlite3.Row
# cursor = db.execute("select * from posts")
# for row in cursor:
#     print(row["path"])
#     data = json.loads(row["metadata"])

