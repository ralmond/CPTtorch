### This is an abstraction of redis combining it with
### tensor serialization/deserialization.
### It only uses the redis operations SET, GET, RPUSH and RPOP.

tred <- R6Class(
    "tred",
    public=list(
        red = NULL,
        device="cpu",
        initialize = function(url="redis://localhost:6379",
                              device=CPTtorch_device()) {
          self$red <- redux::hiredis(url=url)
          self$device <- device
        },
        SETt = function(name,tensor) {
          self$red$SET(name,torch_serialize(tensor))
        },
        SETs = function(name,val) {
          self$red$SET(name,val)
        },
        SETm = function(name,cpt) {
          self$red$SET(name,writeCPT(cpt))
        },
        SETp = function(name,plist) {
          plist <- lapply(plist,as.numeric)
          self$red$SET(name,redux::object_to_bin(plist))
        },
        SETCHUNKS = function(cpt) {
          chunks <- cpt$getChunks()
          cmds <- lapply(seq_len(length(chunks)), \(i) {
            redux::redis$SET(paste("CPT",cpt$child,i,sep="."),
                             torch_serialize(chunks[[i]]))
          })
          self$red$pipeline(.commands=cmds)
        },
        GETt = function(name) {
          torch_load(self$red$GET(name),device=self$device)
        },
        GETs = function(name) {
          as.numeric(self$red$GET(name))
        },
        GETm = function(name) {
          readCPT(self$red$GET(name),self$device)
        },
        GETp=function(name) {
          redux::bin_to_object(self$red$GET(name))
        },
        PUSHt = function(name,tab) {
          self$red$RPUSH(name,torch_serialize(tab))
        },
        ## PLUS addresses the problem of data tables
        ## accumulating in a REDIS list.  If an element
        ## exists in the list, it is popped off and added
        ## to the new value.  As the sum is communative and
        ## associative, this should not be a problem.
        ## In a race condition where another thread tries to
        ## add data while the sum is taking place, this will
        ## result in extending the list.  The Mstep still
        ## sums all of the elements of the list so this should
        ## work.
        PLUSt = function(name,tab) {
          tab1 <- self$POPt(name)
          if (is.null(tab1)) {
            self$PUSHt(name,tab)
          } else {
            self$PUSHt(name,with_no_grad(tab1$add_(tab)))
          }
        },
        POPt = function(name) {
          val <- self$red$RPOP(name)
          if (is.null(val)) return(NULL)
          torch_load(val,device=self$device)
        },
        PUSHs = function(name,val) {
          self$red$RPUSH(name,val)
        },
        PLUSs = function(name,val) {
          val1 <- self$POPs(name)
          if (is.null(val1)) {
            self$PUSHs(name,val)
          } else {
            self$PUSHs(name,val+val1)
          }
        },
        POPs = function(name) {
          val <- self$red$LPOP(name)
          if (is.null(val)) return(NULL)
          as.numeric(val)
        },
        PUSHp = function(name,plist) {
          plist <- lapply(plist,as.numeric)
          self$red$RPUSH(name,redux::object_to_bin(plist))
        },
        POPp=function(name) {
          redux::bin_to_object(self$red$LPOP(name))
        }
    )
)

