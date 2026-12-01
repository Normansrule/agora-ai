//! Just enough HTTP/1.1 to talk to a server on this computer: one request per connection, a body of known
//! length or in chunks, and limits on every line and header so a misbehaving server cannot exhaust memory.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

const MAX_LINE: u64 = 16 * 1024;
const MAX_HEADERS: usize = 100;

pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Box<dyn BufRead + Send>,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
    /// The whole body as text, up to `limit` bytes.
    pub fn text(mut self, limit: u64) -> io::Result<String> {
        let mut s = String::new();
        (&mut self.body).take(limit).read_to_string(&mut s)?;
        Ok(s)
    }
}

fn read_line_limited<R: BufRead>(r: &mut R, line: &mut String) -> io::Result<usize> {
    line.clear();
    let n = r.by_ref().take(MAX_LINE).read_line(line)?;
    if n as u64 == MAX_LINE && !line.ends_with('\n') {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "a line from the server is too long"));
    }
    Ok(n)
}

/// A body sent in chunks (`Transfer-Encoding: chunked`), as Ollama streams its replies.
struct Chunked<R: BufRead> {
    inner: R,
    left: u64,
    done: bool,
}

impl<R: BufRead> Read for Chunked<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.done || buf.is_empty() {
            return Ok(0);
        }
        if self.left == 0 {
            let mut line = String::new();
            if read_line_limited(&mut self.inner, &mut line)? == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the reply ended inside a chunk header"));
            }
            let size = line.trim().split(';').next().unwrap_or("").trim();
            let size = u64::from_str_radix(size, 16).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "a chunk size is not a number"))?;
            if size == 0 {
                loop {
                    let n = read_line_limited(&mut self.inner, &mut line)?;
                    if n == 0 || line.trim().is_empty() {
                        break;
                    }
                }
                self.done = true;
                return Ok(0);
            }
            self.left = size;
        }
        let want = self.left.min(buf.len() as u64) as usize;
        let n = self.inner.read(&mut buf[..want])?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the reply ended inside a chunk"));
        }
        self.left -= n as u64;
        if self.left == 0 {
            let mut crlf = [0u8; 2];
            self.inner.read_exact(&mut crlf)?;
        }
        Ok(n)
    }
}

/// Sends one request and returns the status, headers, and a reader over the body.
pub fn request(
    addr: SocketAddr,
    host: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    connect_timeout: Duration,
    read_timeout: Duration,
) -> io::Result<Response> {
    let mut stream = TcpStream::connect_timeout(&addr, connect_timeout)?;
    stream.set_read_timeout(Some(read_timeout))?;
    stream.set_write_timeout(Some(connect_timeout.max(Duration::from_secs(5))))?;
    stream.set_nodelay(true)?;
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: agora-ai/{}\r\nAccept: application/json, application/x-ndjson\r\nConnection: close\r\n",
        env!("CARGO_PKG_VERSION")
    );
    if let Some(b) = body {
        head.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n", b.len()));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    if let Some(b) = body {
        stream.write_all(b)?;
    }
    stream.flush()?;

    let mut r = BufReader::new(stream);
    let mut line = String::new();
    if read_line_limited(&mut r, &mut line)? == 0 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the server closed the connection without replying"));
    }
    let mut parts = line.split_whitespace();
    let proto = parts.next().unwrap_or("");
    let status: u16 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    if !proto.starts_with("HTTP/1.") || status == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "the reply is not HTTP/1.x"));
    }
    let mut headers = Vec::new();
    loop {
        if read_line_limited(&mut r, &mut line)? == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the reply ended inside its headers"));
        }
        let l = line.trim_end_matches(['\r', '\n']);
        if l.is_empty() {
            break;
        }
        if headers.len() >= MAX_HEADERS {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "the reply has too many headers"));
        }
        if let Some((k, v)) = l.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let chunked = headers.iter().any(|(k, v)| k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked"));
    let length = headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-length")).and_then(|(_, v)| v.parse::<u64>().ok());
    let body: Box<dyn BufRead + Send> = if chunked {
        Box::new(BufReader::new(Chunked { inner: r, left: 0, done: false }))
    } else if let Some(n) = length {
        Box::new(r.take(n))
    } else {
        Box::new(r)
    };
    Ok(Response { status, headers, body })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn chunked_bodies_are_put_back_together() {
        let raw = b"5\r\nhello\r\n7;ext=1\r\n, world\r\n0\r\nTrailer: x\r\n\r\n";
        let mut c = Chunked { inner: Cursor::new(&raw[..]), left: 0, done: false };
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        assert_eq!(s, "hello, world");
    }

    #[test]
    fn a_cut_off_chunk_is_an_error() {
        let raw = b"a\r\nhello";
        let mut c = Chunked { inner: Cursor::new(&raw[..]), left: 0, done: false };
        let mut s = String::new();
        assert!(c.read_to_string(&mut s).is_err());
        let bad = b"zz\r\nhello\r\n";
        let mut c = Chunked { inner: Cursor::new(&bad[..]), left: 0, done: false };
        assert!(c.read_to_string(&mut String::new()).is_err());
    }
}
