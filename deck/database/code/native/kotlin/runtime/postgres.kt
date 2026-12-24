// PostgreSQL driver over JVM JDBC (`jdbc:postgresql://`). Reached through `native/kotlin/database/postgres.term`.
object postgres {
    private val allowedJdbcParams = setOf(
        "ssl",
        "sslmode",
        "connecttimeout",
        "sockettimeout",
        "logintimeout",
        "applicationname",
        "currentschema",
        "targetservertype",
        "preparethreshold",
        "tcpkeepalive",
        "rewritebatchedinserts",
        "binarytransfer",
        "options",
        "user",
        "password",
        "channelbinding",
        "gssencmode",
        "cancelSignalTimeout".lowercase(),
        "defaultrowfetchsize",
    )

    private val blockedJdbcParams = setOf(
        "socketfactory",
        "socketfactoryarg",
        "sslfactory",
        "sslfactoryarg",
        "sslpasswordcallback",
        "sslkey",
        "sslcert",
        "sslrootcert",
        "loggerfile",
        "loggerlevel",
        "authenticationpluginclassname",
        "jaasapplicationname",
        "jaaslogin",
        "kerberosservername",
        "localSocketAddress".lowercase(),
    )

    private fun isIdentifierChar(ch: Char): Boolean =
        ch in 'a'..'z' || ch in 'A'..'Z' || ch in '0'..'9' || ch == '_' || ch.code >= 0x80

    private fun isTagStartChar(ch: Char): Boolean =
        ch in 'a'..'z' || ch in 'A'..'Z' || ch == '_' || ch.code >= 0x80

    private fun isTagPartChar(ch: Char): Boolean =
        isTagStartChar(ch) || ch in '0'..'9'

    // Parse a PostgreSQL `$tag$` or `$$` opening delimiter at `start`,
    // returning the full delimiter string (including both `$`) or null.
    private fun matchDollarQuoteTag(sql: String, start: Int): String? {
        if (start >= sql.length || sql[start] != '$') return null
        val n = sql.length
        if (start + 1 < n && sql[start + 1] == '$') return "$$"
        if (start + 1 >= n || !isTagStartChar(sql[start + 1])) return null
        var j = start + 2
        while (j < n && isTagPartChar(sql[j])) {
            j += 1
        }
        if (j < n && sql[j] == '$') {
            return sql.substring(start, j + 1)
        }
        return null
    }

    // Properly lex PostgreSQL SQL, preserving single-quoted strings (including
    // `E'...'` backslash escapes and `''`), double-quoted identifiers (`""`),
    // `--` line comments, nested `/* ... */` block comments, and `$$`/`$tag$`
    // dollar-quoted strings, while rewriting outside `$N` placeholders to `?`
    // and reordering/duplicating bound parameters to match every `$N` occurrence.
    fun rewritePlaceholders(sql: String, params: List<Any>): Pair<String, List<Any>> {
        val out = StringBuilder(sql.length)
        val reordered = ArrayList<Any>(params.size)
        val n = sql.length
        var i = 0
        while (i < n) {
            val ch = sql[i]
            // Line comment `-- ... \n`
            if (ch == '-' && i + 1 < n && sql[i + 1] == '-') {
                val start = i
                i += 2
                while (i < n && sql[i] != '\n') i += 1
                if (i < n && sql[i] == '\n') i += 1
                out.append(sql, start, i)
                continue
            }
            // Nested block comment `/* ... */`
            if (ch == '/' && i + 1 < n && sql[i + 1] == '*') {
                val start = i
                var depth = 1
                i += 2
                while (i < n && depth > 0) {
                    if (sql[i] == '/' && i + 1 < n && sql[i + 1] == '*') {
                        depth += 1
                        i += 2
                    } else if (sql[i] == '*' && i + 1 < n && sql[i + 1] == '/') {
                        depth -= 1
                        i += 2
                    } else {
                        i += 1
                    }
                }
                out.append(sql, start, i)
                continue
            }
            // Escape string `E'...'` / `e'...'` (only when not preceded by identifier char)
            if ((ch == 'E' || ch == 'e') && i + 1 < n && sql[i + 1] == '\'' &&
                (i == 0 || !isIdentifierChar(sql[i - 1]))
            ) {
                val start = i
                i += 2
                while (i < n) {
                    val c = sql[i]
                    if (c == '\\' && i + 1 < n) {
                        i += 2
                    } else if (c == '\'') {
                        if (i + 1 < n && sql[i + 1] == '\'') {
                            i += 2
                        } else {
                            i += 1
                            break
                        }
                    } else {
                        i += 1
                    }
                }
                out.append(sql, start, i)
                continue
            }
            // Standard single-quoted string `'...'`
            if (ch == '\'') {
                val start = i
                i += 1
                while (i < n) {
                    if (sql[i] == '\'') {
                        if (i + 1 < n && sql[i + 1] == '\'') {
                            i += 2
                        } else {
                            i += 1
                            break
                        }
                    } else {
                        i += 1
                    }
                }
                out.append(sql, start, i)
                continue
            }
            // Double-quoted identifier `"..."`
            if (ch == '"') {
                val start = i
                i += 1
                while (i < n) {
                    if (sql[i] == '"') {
                        if (i + 1 < n && sql[i + 1] == '"') {
                            i += 2
                        } else {
                            i += 1
                            break
                        }
                    } else {
                        i += 1
                    }
                }
                out.append(sql, start, i)
                continue
            }
            // Dollar-quoted string or `$N` positional parameter
            if (ch == '$') {
                val tag = matchDollarQuoteTag(sql, i)
                if (tag != null) {
                    val start = i
                    i += tag.length
                    val closeAt = sql.indexOf(tag, i)
                    i = if (closeAt >= 0) closeAt + tag.length else n
                    out.append(sql, start, i)
                    continue
                }
                if (i + 1 < n && sql[i + 1] in '0'..'9' &&
                    (i == 0 || !isIdentifierChar(sql[i - 1]))
                ) {
                    var j = i + 1
                    while (j < n && sql[j] in '0'..'9') j += 1
                    if (j < n && isIdentifierChar(sql[j])) {
                        out.append(sql, i, j)
                        i = j
                        continue
                    }
                    val indexStr = sql.substring(i + 1, j)
                    val oneBased = indexStr.toIntOrNull()
                        ?: throw IllegalArgumentException("Invalid PostgreSQL placeholder: \$$indexStr")
                    if (oneBased < 1 || oneBased > params.size) {
                        throw IllegalArgumentException(
                            "PostgreSQL parameter \$$oneBased out of range (1..${params.size})"
                        )
                    }
                    out.append('?')
                    reordered.add(params[oneBased - 1])
                    i = j
                    continue
                }
            }
            out.append(ch)
            i += 1
        }
        return Pair(out.toString(), reordered)
    }

    // Validate and normalize a PostgreSQL JDBC connection URL, strictly
    // enforcing the `jdbc:postgresql://` scheme and blocking dangerous
    // PostgreSQL JDBC gadget properties (`socketFactory`, `sslfactory`,
    // `loggerFile`, `authenticationPluginClassName`, etc.).
    fun validateJdbcUrl(rawUrl: String): String {
        val trimmed = rawUrl.trim()
        if (trimmed.isEmpty()) {
            throw IllegalArgumentException("PostgreSQL JDBC URL must not be empty")
        }
        for (c in trimmed) {
            if (c.code < 0x20 || c.code == 0x7F || c == '\r' || c == '\n' || c == ';') {
                throw IllegalArgumentException("PostgreSQL JDBC URL contains forbidden control or delimiter character")
            }
        }
        val normalized = when {
            trimmed.startsWith("jdbc:postgresql://") -> trimmed
            trimmed.startsWith("postgres://") -> "jdbc:postgresql://" + trimmed.removePrefix("postgres://")
            trimmed.startsWith("postgresql://") -> "jdbc:postgresql://" + trimmed.removePrefix("postgresql://")
            else -> throw IllegalArgumentException(
                "Only jdbc:postgresql://, postgres://, or postgresql:// URLs are permitted"
            )
        }
        val qIdx = normalized.indexOf('?')
        if (qIdx >= 0) {
            val query = normalized.substring(qIdx + 1)
            val pairs = query.split('&')
            for (pair in pairs) {
                if (pair.isEmpty()) continue
                val eqIdx = pair.indexOf('=')
                val rawKey = if (eqIdx >= 0) pair.substring(0, eqIdx) else pair
                val decodedKey = try {
                    java.net.URLDecoder.decode(rawKey, "UTF-8")
                } catch (_: Exception) {
                    throw IllegalArgumentException("Malformed percent-encoding in JDBC parameter name")
                }
                val lowerKey = decodedKey.trim().lowercase()
                if (lowerKey.isEmpty() || lowerKey in blockedJdbcParams || lowerKey !in allowedJdbcParams) {
                    throw IllegalArgumentException(
                        "Disallowed PostgreSQL JDBC URL parameter: $decodedKey"
                    )
                }
            }
        }
        return normalized
    }

    private fun bindParams(stmt: java.sql.PreparedStatement, params: List<Any>) {
        params.forEachIndexed { idx, item ->
            val pIdx = idx + 1
            when (item) {
                is String -> stmt.setString(pIdx, item)
                is Long -> stmt.setLong(pIdx, item)
                is Int -> stmt.setLong(pIdx, item.toLong())
                is Double -> stmt.setDouble(pIdx, item)
                is Float -> stmt.setDouble(pIdx, item.toDouble())
                is Boolean -> stmt.setBoolean(pIdx, item)
                is ByteArray -> stmt.setBytes(pIdx, item)
                else -> stmt.setNull(pIdx, java.sql.Types.NULL)
            }
        }
    }

    private fun decodeRow(rs: java.sql.ResultSet, meta: java.sql.ResultSetMetaData, colCount: Int): LinkedHashMap<String, Any> {
        val row = LinkedHashMap<String, Any>()
        for (c in 1..colCount) {
            val name = meta.getColumnLabel(c)
            val rawVal = rs.getObject(c)
            row[name] = when (rawVal) {
                null -> Unit
                is Int -> rawVal.toLong()
                is Short -> rawVal.toLong()
                is Byte -> rawVal.toLong()
                is Float -> rawVal.toDouble()
                else -> rawVal
            }
        }
        return row
    }

    private fun ensureConnection(box: MutableMap<String, Any?>): java.sql.Connection {
        var conn = box["conn"] as? java.sql.Connection
        if (conn == null || conn.isClosed) {
            val jdbcUrl = validateJdbcUrl((box["url"] as? String) ?: "")
            conn = java.sql.DriverManager.getConnection(jdbcUrl)
            box["conn"] = conn
            box["state"] = "ready"
        }
        return conn!!
    }

    fun takeError(dock: Any): String {
        @Suppress("UNCHECKED_CAST")
        val box = dock as? MutableMap<String, Any?> ?: return "invalid postgres handle"
        val msg = (box["error"] as? String) ?: ""
        box["error"] = ""
        return msg
    }

    fun poolState(dock: Any): String {
        val box = dock as? Map<*, *> ?: return "closed"
        return (box["state"] as? String) ?: "closed"
    }

    fun makePool(url: String, limit: Long, idle: Long): Any {
        return try {
            val jdbcUrl = validateJdbcUrl(url)
            mutableMapOf<String, Any?>(
                "url" to jdbcUrl,
                "limit" to limit,
                "idle" to idle,
                "state" to "unopened",
                "conn" to null,
                "error" to "",
            ) as Any
        } catch (err: Throwable) {
            mutableMapOf<String, Any?>(
                "url" to "",
                "limit" to limit,
                "idle" to idle,
                "state" to "closed",
                "conn" to null,
                "error" to ("invalid postgres JDBC URL: " + (err.message ?: err.toString())),
            ) as Any
        }
    }

    suspend fun queryAll(dock: Any, sql: String, params: List<Any>): MutableList<Any> {
        @Suppress("UNCHECKED_CAST")
        val box = dock as? MutableMap<String, Any?> ?: return mutableListOf()
        box["error"] = ""
        if (box["state"] == "closed") {
            box["error"] = "postgres pool is closed"
            return mutableListOf()
        }
        return try {
            val conn = ensureConnection(box)
            val (jdbcSql, orderedParams) = rewritePlaceholders(sql, params)
            conn.prepareStatement(jdbcSql).use { stmt ->
                bindParams(stmt, orderedParams)
                stmt.executeQuery().use { rs ->
                    val meta = rs.metaData
                    val colCount = meta.columnCount
                    val out = mutableListOf<Any>()
                    while (rs.next()) {
                        out.add(decodeRow(rs, meta, colCount))
                    }
                    out
                }
            }
        } catch (err: Throwable) {
            box["error"] = "postgres query failed: " + (err.message ?: err.toString())
            mutableListOf()
        }
    }

    suspend fun queryFirst(dock: Any, sql: String, params: List<Any>): Any {
        @Suppress("UNCHECKED_CAST")
        val box = dock as? MutableMap<String, Any?> ?: return (Unit as Any)
        box["error"] = ""
        if (box["state"] == "closed") {
            box["error"] = "postgres pool is closed"
            return (Unit as Any)
        }
        return try {
            val conn = ensureConnection(box)
            val (jdbcSql, orderedParams) = rewritePlaceholders(sql, params)
            conn.prepareStatement(jdbcSql).use { stmt ->
                bindParams(stmt, orderedParams)
                stmt.executeQuery().use { rs ->
                    if (!rs.next()) return (Unit as Any)
                    val meta = rs.metaData
                    decodeRow(rs, meta, meta.columnCount) as Any
                }
            }
        } catch (err: Throwable) {
            box["error"] = "postgres query failed: " + (err.message ?: err.toString())
            Unit as Any
        }
    }

    suspend fun execute(dock: Any, sql: String, params: List<Any>): Long {
        @Suppress("UNCHECKED_CAST")
        val box = dock as? MutableMap<String, Any?> ?: return 0L
        box["error"] = ""
        if (box["state"] == "closed") {
            box["error"] = "postgres pool is closed"
            return 0L
        }
        return try {
            val conn = ensureConnection(box)
            val (jdbcSql, orderedParams) = rewritePlaceholders(sql, params)
            conn.prepareStatement(jdbcSql).use { stmt ->
                bindParams(stmt, orderedParams)
                stmt.executeUpdate().toLong()
            }
        } catch (err: Throwable) {
            box["error"] = "postgres execute failed: " + (err.message ?: err.toString())
            0L
        }
    }

    suspend fun checkoutClient(dock: Any): Any {
        val parent = dock as? Map<*, *>
        val rawUrl = (parent?.get("url") as? String) ?: ""
        val child = mutableMapOf<String, Any?>(
            "url" to rawUrl,
            "state" to "closed",
            "conn" to null,
            "error" to "",
        )
        if (parent == null || parent["state"] == "closed") {
            child["error"] = "postgres pool is closed"
            return child as Any
        }
        try {
            val jdbcUrl = validateJdbcUrl(rawUrl)
            child["url"] = jdbcUrl
            val conn = java.sql.DriverManager.getConnection(jdbcUrl)
            child["conn"] = conn
            child["state"] = "ready"
        } catch (err: Throwable) {
            child["error"] = "postgres checkout failed: " + (err.message ?: err.toString())
        }
        return child as Any
    }

    private fun closeConnection(dock: Any) {
        @Suppress("UNCHECKED_CAST")
        val box = dock as? MutableMap<String, Any?> ?: return
        val conn = box["conn"] as? java.sql.Connection
        if (conn != null) {
            try { conn.close() } catch (_: Throwable) {}
            box["conn"] = null
        }
        box["state"] = "closed"
    }

    fun releaseClient(dock: Any) {
        closeConnection(dock)
    }

    fun discardClient(dock: Any) {
        closeConnection(dock)
    }

    suspend fun close(dock: Any) {
        closeConnection(dock)
    }
}
