\name{scoreStats}
\alias{scoreStats}
\alias{scoreOne}
\alias{calcStats}
\title{Scores one Student Record and Calculates Statistics}
\description{

  The function \code{scoreOne} scores a record for a single student.
  The function \code{calcStats} calculates statistics for that student.
  The function \code{scoreStats} does both.

}
\usage{
scoreOne(isubj, data = DATA, tred = TRED)
calcStats(sm, isubj, statlist = STATLIST)
scoreStats(isubj, data = DATA, statlist = STATLIST, tred = TRED)
}
\arguments{
  \item{isubj}{Which subject (data row) is being processed.}
  \item{sm}{A tensor giving the scored student model,
    the output of \code{scoreOne}.}
  \item{data}{A matrix in which the rows are subjects and the columns are
    items.  Defaults to the global variable \code{DATA}.}
  \item{statlist}{A list of \code{\link{Statistic}} objects.  Defaults to
    the global variable \code{STATLIST}.}
  \item{tred}{A \code{\link{tred}} object linking to a Redis instance.
    Defaults to the global variable \code{TRED}.}
}
\details{

  The function \code{scoreOne} scores one row of the data table, returning a
  tensor giving the student model for the subject.  This is fed into
  \code{calcStats} which calculates statistics based on the current value of
  the student model.  It also gets fed into \code{\link{EstepScore}} to compute
  tables.

}
\value{

  The function \code{scoreOne} gets the model information from Redis.
  It assumes that the baseline proficiency model is found in \dQuote{CPT.prof}
  and that evidence models can be found in \dQuote{CPT.\var{colname}} where
  \var{colname} is the name of the column in \code{data}.

  The function \code{scoreOne} returns a tensor with the student model.
  This is a tensor over all proficiency variables.

  The functions \code{calcStats} and \code{scoreStats} return a data frame
  one row giving the value of the statistics, plus a column \code{isubj}
  telling which subject this row is for.


}
\author{Russell Almond}
\note{

  The function \code{scoreStats} is designed to be run in a cluster process,
  loop over clusters.  In this case, \code{DATA} and \code{STATLIST} need to
  be copied to the clusters.  The \code{TRED} object also needs to be built
  in the clusters, and the proficiency and evidence models need to be
  exported to the cluster by a call to \code{\link{buildProficiencies}} and
  \code{\link{tred}$SETCHUNKS}.

}
\seealso{
  \code{\link{tred}}, \code{\link{buildProficiencies}}, \code{\link{EStepScore}}
}
\examples{
\dontrun{
## Assumes FACTORS, EMS, DATA, STATLIST are already set
rurl <- "redis://localhost:6379"
TRED <- tred$new(rurl)
buildProficiencies(FACTORS,TRED)
lapply(EMS,\(em) TRED$SETCHUNKS(em))

cl <- makeCluster(detectCores()-2)
clusterCall(cl,\(){library(CPTtorch)})
clusterExport(cl,"rurl")
clusterCall(cl,\(){TRED <<- tred$new(rurl)})
clusterExport(cl,c("DATA","STATLIST")

scores <- parLapply(cl,1:nstudents,scoreStats) |>
  purrr::list_rbind()
row.names(scores) <- row.names(DATA)
}
}
\keyword{ math }
\concept{ cpt }
\concept{ scoring }
